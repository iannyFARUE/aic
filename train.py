import os
import re
import json
import random
from collections import Counter

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm


########################################
# Config
########################################

class Config:
    data_dir = "data/Flickr8k"
    images_dir = os.path.join(data_dir, "Images")
    captions_file = os.path.join(data_dir, "captions.txt")

    # Training split ratios
    train_ratio = 0.8
    val_ratio = 0.1  # test = 0.1

    # Vocabulary
    min_freq = 5
    max_caption_len = 40  # after tokenization

    # Model
    embed_dim = 256
    encoder_dim = 512   # after projection from CNN features
    decoder_dim = 512
    attention_dim = 256

    # Optimization
    batch_size = 64
    num_workers = 4
    lr = 1e-4
    num_epochs = 10
    grad_clip = 5.0
    device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
    )

    # Special tokens
    pad_token = "<pad>"
    start_token = "<start>"
    end_token = "<end>"
    unk_token = "<unk>"

cfg = Config()


########################################
# Utils: tokenization and cleaning
########################################

def clean_caption(caption: str) -> str:
    # Lowercase, remove non-alphanumeric except basic punctuation
    caption = caption.lower().strip()
    caption = re.sub(r"[^a-z0-9,.!?']", " ", caption)
    caption = re.sub(r"\s+", " ", caption).strip()
    return caption

def tokenize(caption: str):
    # Very simple whitespace tokenization
    return caption.split()


########################################
# Step 1: Build Vocabulary
########################################

class Vocabulary:
    def __init__(self, min_freq=5):
        self.min_freq = min_freq
        self.freqs = Counter()
        self.stoi = {}
        self.itos = []

        self.pad_token = cfg.pad_token
        self.start_token = cfg.start_token
        self.end_token = cfg.end_token
        self.unk_token = cfg.unk_token

    def build(self, all_captions):
        for cap in all_captions:
            tokens = tokenize(clean_caption(cap))
            self.freqs.update(tokens)

        # Special tokens first
        self.itos = [
            self.pad_token,
            self.start_token,
            self.end_token,
            self.unk_token,
        ]
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

        for word, freq in self.freqs.items():
            if freq >= self.min_freq and word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)

    def numericalize(self, caption: str):
        tokens = tokenize(clean_caption(caption))
        return [self.stoi.get(tok, self.stoi[self.unk_token]) for tok in tokens]

    def __len__(self):
        return len(self.itos)


########################################
# Step 2: Load captions and split
########################################

def load_captions(captions_file):
    """
    Returns:
        image2caps: dict[image_name] = [caption1, caption2, ...]
        all_pairs: list of (image_name, caption)
    """
    image2caps = {}
    all_pairs = []

    with open(captions_file, "r") as f:
        for line in f:
            if not line.strip():
                continue

            # Split on first comma only — captions may also contain commas!
            img_id, caption = line.strip().split(",", 1)

            img_name = img_id.strip()
            caption = caption.strip()

            # Skip header or any non-image row like "image,caption"
            if not img_id.lower().endswith(".jpg"):
                # print("Skipping non-image row:", line)  # optional debug
                continue

            image2caps.setdefault(img_name, []).append(caption)
            all_pairs.append((img_name, caption))

    return image2caps, all_pairs


def train_val_test_split(all_pairs, train_ratio=0.8, val_ratio=0.1, seed=42):
    random.seed(seed)
    random.shuffle(all_pairs)
    n = len(all_pairs)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)
    train_data = all_pairs[:n_train]
    val_data = all_pairs[n_train:n_train + n_val]
    test_data = all_pairs[n_train + n_val:]
    return train_data, val_data, test_data


########################################
# Step 3: Dataset
########################################

class FlickrCaptionDataset(Dataset):
    def __init__(self, image_caption_pairs, images_dir, vocab: Vocabulary,
                 transform=None, max_len=40):
        self.data = image_caption_pairs
        self.images_dir = images_dir
        self.vocab = vocab
        self.transform = transform
        self.max_len = max_len

        self.start_idx = vocab.stoi[cfg.start_token]
        self.end_idx = vocab.stoi[cfg.end_token]
        self.pad_idx = vocab.stoi[cfg.pad_token]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, caption = self.data[idx]
        img_path = os.path.join(self.images_dir, img_name)

        # Load image
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Encode caption: <start> tokens <end>
        token_ids = self.vocab.numericalize(caption)
        token_ids = token_ids[: self.max_len - 2]  # room for start/end
        caption_ids = [self.start_idx] + token_ids + [self.end_idx]
        length = len(caption_ids)

        return image, torch.tensor(caption_ids, dtype=torch.long), length


def collate_fn(batch):
    """
    batch: list of (image, caption_tensor, length)
    Pads captions to max_len in batch.
    """
    images, captions, lengths = zip(*batch)
    images = torch.stack(images, dim=0)

    max_len = max(lengths)
    padded_captions = torch.full(
        (len(captions), max_len),
        fill_value=cfg.pad_token_id if hasattr(cfg, "pad_token_id") else 0,
        dtype=torch.long,
    )

    # but we don't have cfg.pad_token_id yet. We'll set it after vocab build.
    # So we'll override this correctly in create_loaders.
    raise NotImplementedError


class CaptionCollate:
    def __init__(self, pad_idx: int):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        """
        batch: list of (image, caption_tensor, length)
        Pads captions to max_len in batch.
        """
        import torch  # if not already imported at top

        images, captions, lengths = zip(*batch)
        images = torch.stack(images, dim=0)

        max_len = max(lengths)
        padded_captions = torch.full(
            (len(captions), max_len),
            fill_value=self.pad_idx,
            dtype=torch.long,
        )

        for i, cap in enumerate(captions):
            end = cap.shape[0]
            padded_captions[i, :end] = cap

        lengths = torch.tensor(lengths, dtype=torch.long)

        return images, padded_captions, lengths

########################################
# Step 4: Encoder (CNN)
########################################

class EncoderCNN(nn.Module):
    def __init__(self, encoded_image_size=14, encoder_dim=512):
        super().__init__()
        self.enc_image_size = encoded_image_size

        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # Remove linear and pool layers (keep conv5_x)
        modules = list(resnet.children())[:-2]
        self.cnn = nn.Sequential(*modules)

        # Resize spatial dimensions to encoded_image_size x encoded_image_size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))

        # Optional projection: 2048 -> encoder_dim
        self.conv_project = nn.Conv2d(2048, encoder_dim, kernel_size=1, stride=1)

        self.fine_tune(False)

    def forward(self, images):
        """
        images: (B, 3, H, W)
        returns: (B, L, encoder_dim) where L = enc_image_size^2
        """
        features = self.cnn(images)  # (B, 2048, H', W')
        features = self.adaptive_pool(features)  # (B, 2048, enc_size, enc_size)
        features = self.conv_project(features)   # (B, encoder_dim, enc_size, enc_size)
        B, D, H, W = features.size()
        features = features.permute(0, 2, 3, 1).view(B, -1, D)  # (B, L, D)
        return features

    def fine_tune(self, fine_tune=True):
        for p in self.cnn.parameters():
            p.requires_grad = False
        # Optionally unfreeze later layers
        for c in list(self.cnn.children())[-2:]:
            for p in c.parameters():
                p.requires_grad = fine_tune


########################################
# Step 5: Attention + Decoder
########################################

class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        """
        encoder_out: (B, L, encoder_dim)
        decoder_hidden: (B, decoder_dim)
        returns: context (B, encoder_dim), alpha (B, L)
        """
        att1 = self.encoder_att(encoder_out)  # (B, L, att_dim)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)  # (B, 1, att_dim)
        att = self.full_att(self.relu(att1 + att2)).squeeze(2)  # (B, L)
        alpha = self.softmax(att)                              # (B, L)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (B, encoder_dim)
        return context, alpha


class DecoderWithAttention(nn.Module):
    def __init__(self, vocab_size, embed_dim, encoder_dim, decoder_dim, attention_dim, pad_idx):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx

        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)

        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)  # optional gate
        self.sigmoid = nn.Sigmoid()

        self.fc = nn.Linear(decoder_dim, vocab_size)
        self.dropout = nn.Dropout(0.5)

    def init_hidden_state(self, encoder_out):
        # encoder_out: (B, L, encoder_dim)
        mean_encoder = encoder_out.mean(dim=1)  # (B, encoder_dim)
        h = self.init_h(mean_encoder)           # (B, decoder_dim)
        c = self.init_c(mean_encoder)
        return h, c

    def forward(self, encoder_out, captions, lengths):
        """
        encoder_out: (B, L, encoder_dim)
        captions: (B, max_len)
        lengths: (B,) true lengths (including <start>/<end>)
        returns: scores (B, max_len-1, vocab_size), sorted_captions, decode_lengths, alphas
        """
        batch_size = encoder_out.size(0)
        L = encoder_out.size(1)

        # Sort by lengths (descending) for convenience
        lengths_sorted, sort_idx = lengths.sort(dim=0, descending=True)
        encoder_out = encoder_out[sort_idx]
        captions = captions[sort_idx]

        # Embeddings
        embeddings = self.embedding(captions)  # (B, max_len, embed_dim)

        # Initialize LSTM state
        h, c = self.init_hidden_state(encoder_out)

        # We don't predict for the last token (<end>);
        # decode_lengths = lengths - 1
        decode_lengths = (lengths_sorted - 1).tolist()
        max_decode_len = max(decode_lengths)

        # Prepare tensors to hold outputs
        predictions = torch.zeros(batch_size, max_decode_len, self.vocab_size).to(encoder_out.device)
        alphas = torch.zeros(batch_size, max_decode_len, L).to(encoder_out.device)

        for t in range(max_decode_len):
            batch_t = sum([l > t for l in decode_lengths])
            encoder_out_t = encoder_out[:batch_t]
            h_t = h[:batch_t]
            c_t = c[:batch_t]
            embeddings_t = embeddings[:batch_t, t, :]  # (batch_t, embed_dim)

            # Attention
            context, alpha = self.attention(encoder_out_t, h_t)
            gate = self.sigmoid(self.f_beta(h_t))  # gating scalar
            context = gate * context

            # LSTM step
            lstm_input = torch.cat([embeddings_t, context], dim=1)
            h_new, c_new = self.lstm_cell(lstm_input, (h_t, c_t))

            # Save back
            h = torch.cat([h_new, h[batch_t:]], dim=0)
            c = torch.cat([c_new, c[batch_t:]], dim=0)

            # Prediction
            preds = self.fc(self.dropout(h_new))  # (batch_t, vocab_size)
            predictions[:batch_t, t, :] = preds
            alphas[:batch_t, t, :] = alpha

        return predictions, captions, decode_lengths, alphas, sort_idx


########################################
# Step 6: Training & Evaluation
########################################

def create_dataloaders():
    # Load captions and split
    image2caps, all_pairs = load_captions(cfg.captions_file)
    train_pairs, val_pairs, test_pairs = train_val_test_split(
        all_pairs, cfg.train_ratio, cfg.val_ratio
    )

    # Build vocab from *train* captions only
    vocab = Vocabulary(min_freq=cfg.min_freq)
    vocab.build([cap for _, cap in train_pairs])

    # Attach pad token index to config for convenience
    cfg.pad_token_id = vocab.stoi[cfg.pad_token]

    # Image transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    train_dataset = FlickrCaptionDataset(
        train_pairs, cfg.images_dir, vocab,
        transform=train_transform,
        max_len=cfg.max_caption_len
    )
    val_dataset = FlickrCaptionDataset(
        val_pairs, cfg.images_dir, vocab,
        transform=val_transform,
        max_len=cfg.max_caption_len
    )
    test_dataset = FlickrCaptionDataset(
        test_pairs, cfg.images_dir, vocab,
        transform=val_transform,
        max_len=cfg.max_caption_len
    )

    collate = CaptionCollate(pad_idx=cfg.pad_token_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )

    # 🔹 Return loaders + vocab + splits for BLEU later
    return train_loader, val_loader, test_loader, vocab, image2caps, train_pairs, val_pairs, test_pairs



def train_one_epoch(encoder, decoder, criterion, optimizer, train_loader, epoch):
    encoder.train()
    decoder.train()

    device = cfg.device
    total_loss = 0.0

    for images, captions, lengths in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
        images = images.to(device)
        captions = captions.to(device)
        lengths = lengths.to(device)

        optimizer.zero_grad()

        encoder_out = encoder(images)  # (B, L, enc_dim)
        scores, caps_sorted, decode_lengths, alphas, sort_idx = decoder(
            encoder_out, captions, lengths
        )
        # Targets: next word after each position
        targets = caps_sorted[:, 1:]  # (B, max_len-1)

        # Flatten the predictions and targets
        # We only consider up to decode_lengths for each example
        scores_packed = []
        targets_packed = []
        for i, l in enumerate(decode_lengths):
            scores_packed.append(scores[i, :l, :])
            targets_packed.append(targets[i, :l])

        scores_packed = torch.cat(scores_packed, dim=0)  # (sum_l, vocab)
        targets_packed = torch.cat(targets_packed, dim=0)  # (sum_l,)

        loss = criterion(scores_packed, targets_packed)

        # Optional: doubly stochastic attention (encourage alphas sum to 1 across time)
        alphas_reg = 1.0 * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
        loss = loss + alphas_reg

        loss.backward()
        nn.utils.clip_grad_norm_(decoder.parameters(), cfg.grad_clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


@torch.no_grad()
def validate(encoder, decoder, criterion, val_loader, epoch):
    encoder.eval()
    decoder.eval()
    device = cfg.device
    total_loss = 0.0

    for images, captions, lengths in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
        images = images.to(device)
        captions = captions.to(device)
        lengths = lengths.to(device)

        encoder_out = encoder(images)
        scores, caps_sorted, decode_lengths, alphas, sort_idx = decoder(
            encoder_out, captions, lengths
        )
        targets = caps_sorted[:, 1:]

        scores_packed = []
        targets_packed = []
        for i, l in enumerate(decode_lengths):
            scores_packed.append(scores[i, :l, :])
            targets_packed.append(targets[i, :l])
        scores_packed = torch.cat(scores_packed, dim=0)
        targets_packed = torch.cat(targets_packed, dim=0)

        loss = criterion(scores_packed, targets_packed)
        alphas_reg = 1.0 * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
        loss = loss + alphas_reg

        total_loss += loss.item()

    return total_loss / len(val_loader)


########################################
# Step 7: Inference (Greedy Captioning)
########################################

@torch.no_grad()
def generate_caption(encoder, decoder, image, vocab, max_len=20):
    encoder.eval()
    decoder.eval()

    device = cfg.device
    image = image.to(device)
    encoder_out = encoder(image)  # (1, L, encoder_dim)

    h, c = decoder.init_hidden_state(encoder_out)
    start_idx = vocab.stoi[cfg.start_token]
    end_idx = vocab.stoi[cfg.end_token]

    word_idx = start_idx
    caption_idxs = [start_idx]

    for _ in range(max_len):
        word = torch.tensor([word_idx], dtype=torch.long).to(device)
        embeddings = decoder.embedding(word)  # (1, embed_dim)

        context, alpha = decoder.attention(encoder_out, h)  # (1, encoder_dim)
        gate = decoder.sigmoid(decoder.f_beta(h))
        context = gate * context  # stays (1, encoder_dim)

        # FIX → context is already 2D, same dimension as embeddings
        lstm_input = torch.cat([embeddings, context], dim=1)

        h, c = decoder.lstm_cell(lstm_input, (h, c))
        preds = decoder.fc(h)
        _, next_word = preds.max(dim=1)

        word_idx = next_word.item()
        caption_idxs.append(word_idx)
        if word_idx == end_idx:
            break

    # Convert back to string
    words = []
    for idx in caption_idxs:
        tok = vocab.itos[idx]
        if tok in {cfg.start_token, cfg.end_token, cfg.pad_token}:
            continue
        words.append(tok)

    return " ".join(words)



########################################
# Step 8: BLEU evaluation on test set
########################################

@torch.no_grad()
def evaluate_bleu(encoder, decoder, test_loader, vocab, image2caps):
    device = cfg.device
    encoder.eval()
    decoder.eval()

    references = []
    hypotheses = []

    # deterministic transform for inference (reuse val_transform)
    infer_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    for images, captions, lengths in tqdm(test_loader, desc="BLEU eval"):
        # Here, we don’t strictly need captions from loader; we’ll reload paths
        # but for simplicity we treat each batch as random sample without filenames
        # If you want exact per-image references, adapt Dataset to also return img_name.
        for i in range(images.size(0)):
            img_tensor = images[i].unsqueeze(0)
            hyp = generate_caption(encoder, decoder, img_tensor, vocab)
            hypotheses.append(hyp.split())

            # Dummy reference: use the caption in batch (better would be all 5)
            target_caption = captions[i].tolist()
            tokens = []
            for idx in target_caption:
                tok = vocab.itos[idx]
                if tok in {cfg.start_token, cfg.end_token, cfg.pad_token}:
                    continue
                tokens.append(tok)
            references.append([tokens])  # list of list of tokens

    bleu4 = corpus_bleu(references, hypotheses)
    return bleu4

from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

@torch.no_grad()
def evaluate_bleu_on_test(encoder, decoder, vocab, image2caps, test_pairs):
    """
    Compute BLEU-4 on the test set using all available captions per image.
    """
    device = cfg.device
    encoder.eval()
    decoder.eval()

    # Unique test image names
    test_images = sorted(set(img_name for img_name, _ in test_pairs))

    references = []  # list of list of reference token lists
    hypotheses = []  # list of hypothesis token lists

    # Use the same transform as val/test
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    print(f"Evaluating BLEU on {len(test_images)} test images...")

    for img_name in tqdm(test_images, desc="BLEU test"):
        img_path = os.path.join(cfg.images_dir, img_name)

        # Load and preprocess image
        pil_img = Image.open(img_path).convert("RGB")
        img_tensor = transform(pil_img).unsqueeze(0)  # (1, 3, H, W)

        # Generate hypothesis caption
        hyp_str = generate_caption(encoder, decoder, img_tensor, vocab, max_len=20)
        hyp_tokens = hyp_str.split()
        hypotheses.append(hyp_tokens)

        # Collect all reference captions for this image
        ref_caps = image2caps[img_name]  # list of strings
        ref_tokens = []
        for cap in ref_caps:
            toks = tokenize(clean_caption(cap))  # same tokenization as training
            ref_tokens.append(toks)
        references.append(ref_tokens)

    # BLEU-4 with smoothing
    smoothie = SmoothingFunction().method1
    bleu4 = corpus_bleu(references, hypotheses, smoothing_function=smoothie)
    print(f"Test BLEU-4: {bleu4:.4f}")
    return bleu4



########################################
# Step 9: Main
########################################

def main():
    print("Using device:", cfg.device)

    train_loader, val_loader, test_loader, vocab, image2caps, train_pairs, val_pairs, test_pairs = create_dataloaders()
    vocab_size = len(vocab)
    print("Vocab size:", vocab_size)

    encoder = EncoderCNN(encoder_dim=cfg.encoder_dim).to(cfg.device)
    decoder = DecoderWithAttention(
        vocab_size=vocab_size,
        embed_dim=cfg.embed_dim,
        encoder_dim=cfg.encoder_dim,
        decoder_dim=cfg.decoder_dim,
        attention_dim=cfg.attention_dim,
        pad_idx=vocab.stoi[cfg.pad_token],
    ).to(cfg.device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi[cfg.pad_token])
    params = list(decoder.parameters()) + list(
        filter(lambda p: p.requires_grad, encoder.parameters())
    )
    optimizer = optim.Adam(params, lr=cfg.lr)

    best_val_loss = float("inf")

    for epoch in range(1, cfg.num_epochs + 1):
        train_loss = train_one_epoch(
            encoder, decoder, criterion, optimizer, train_loader, epoch
        )
        val_loss = validate(
            encoder, decoder, criterion, val_loader, epoch
        )

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "vocab": {
                    "itos": vocab.itos,
                    "stoi": vocab.stoi,
                },
                "config": cfg.__dict__,
            }, "best_model.pth")
            print("Saved best model.")

    # Optional BLEU evaluation at the end (rough)
    # bleu4 = evaluate_bleu(encoder, decoder, test_loader, vocab, image2caps=None)
    # print("Test BLEU-4:", bleu4)
        # After qualitative demo, run BLEU on test set
    evaluate_bleu_on_test(encoder, decoder, vocab, image2caps, test_pairs)


@torch.no_grad()
def demo_captions(encoder, decoder, val_loader, vocab, num_examples=5):
    """
    Print a few ground-truth vs generated captions from the validation set.
    """
    encoder.eval()
    decoder.eval()

    device = cfg.device

    # Get one batch from val_loader
    data_iter = iter(val_loader)
    images, captions, lengths = next(data_iter)

    images = images.to(device)
    captions = captions.to(device)

    # Decode ground-truth captions (for display)
    def decode_caption(cap_tensor):
        tokens = []
        for idx in cap_tensor:
            tok = vocab.itos[idx.item()]
            if tok in {cfg.start_token, cfg.end_token, cfg.pad_token}:
                continue
            tokens.append(tok)
        return " ".join(tokens)

    for i in range(min(num_examples, images.size(0))):
        img = images[i].unsqueeze(0)  # shape: (1, 3, H, W)
        gt_caption = decode_caption(captions[i])

        pred_caption = generate_caption(encoder, decoder, img, vocab, max_len=20)

        print(f"\nExample {i+1}:")
        print("  GT :", gt_caption)
        print("  Pred:", pred_caption)

def evaluate_from_checkpoint():
    # Rebuild loaders, vocab, and splits
    train_loader, val_loader, test_loader, vocab, image2caps, train_pairs, val_pairs, test_pairs = create_dataloaders()

    checkpoint = torch.load("best_model.pth", map_location=cfg.device)

    # Restore vocab from checkpoint (overwrite)
    vocab.itos = checkpoint["vocab"]["itos"]
    vocab.stoi = checkpoint["vocab"]["stoi"]

    # Restore config (optional)
    saved_cfg = checkpoint["config"]
    for k, v in saved_cfg.items():
        setattr(cfg, k, v)

    encoder = EncoderCNN(encoder_dim=cfg.encoder_dim).to(cfg.device)
    decoder = DecoderWithAttention(
        vocab_size=len(vocab),
        embed_dim=cfg.embed_dim,
        encoder_dim=cfg.encoder_dim,
        decoder_dim=cfg.decoder_dim,
        attention_dim=cfg.attention_dim,
        pad_idx=vocab.stoi[cfg.pad_token],
    ).to(cfg.device)

    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])

    # Qualitative check (optional)
    demo_captions(encoder, decoder, val_loader, vocab, num_examples=5)

    # Quantitative BLEU
    evaluate_bleu_on_test(encoder, decoder, vocab, image2caps, test_pairs)


# if __name__ == "__main__":
#     # main()  # comment this if you don’t want to retrain
#     evaluate_from_checkpoint()

def demo_from_checkpoint():
    # rebuild dataloaders & vocab (must match training)
    train_loader, val_loader, test_loader, vocab = create_dataloaders()

    # load checkpoint
    checkpoint = torch.load("best_model.pth", map_location=cfg.device)

    # restore vocab from checkpoint (overwrite)
    vocab.itos = checkpoint["vocab"]["itos"]
    vocab.stoi = checkpoint["vocab"]["stoi"]

    # restore config (optional but nice)
    saved_cfg = checkpoint["config"]
    for k, v in saved_cfg.items():
        setattr(cfg, k, v)

    encoder = EncoderCNN(encoder_dim=cfg.encoder_dim).to(cfg.device)
    decoder = DecoderWithAttention(
        vocab_size=len(vocab),
        embed_dim=cfg.embed_dim,
        encoder_dim=cfg.encoder_dim,
        decoder_dim=cfg.decoder_dim,
        attention_dim=cfg.attention_dim,
        pad_idx=vocab.stoi[cfg.pad_token],
    ).to(cfg.device)

    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])

    demo_captions(encoder, decoder, val_loader, vocab, num_examples=5)


# if __name__ == "__main__":
#     # main()          # <- comment this out if you don't want to retrain
#     demo_from_checkpoint()

# if __name__ == "__main__":
#     main()

if __name__ == "__main__":
    # main()  # comment this if you don’t want to retrain
    evaluate_from_checkpoint()
