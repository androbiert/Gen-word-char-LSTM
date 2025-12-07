import json
import os
import torch

def load_vocab(path):
    with open(path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
    stoi = {k: int(v) if isinstance(v, str) and v.isdigit() else v for k, v in vocab['stoi'].items()}
    itos = {int(k): v for k, v in vocab['itos'].items()}
    return stoi, itos

def encode(s: str, stoi: dict):
    return [stoi[c] for c in s if c in stoi]

def decode(ids, itos: dict):
    return ''.join(itos[i] for i in ids)

@torch.no_grad()
def sample_next_token(logits_row, temperature: float = 1.0, top_k: int = None):
    if temperature <= 0:
        temperature = 1e-6
    logits = logits_row / temperature
    if top_k is not None and top_k > 0:
        v, idx = torch.topk(logits, k=min(top_k, logits.numel()))
        mask = torch.full_like(logits, float('-inf'))
        mask[idx] = v
        logits = mask
    probs = torch.softmax(logits, dim=-1)
    idx = torch.multinomial(probs, num_samples=1)
    return idx.item()

import re

def tokenize_words(text):
    text = re.sub(r'([.,;!?()\'"])', r' \1 ', text)
    return text.split()

def build_vocab(tokens):
    unique_tokens = sorted(list(set(tokens)))
    stoi = {t: i for i, t in enumerate(unique_tokens)}
    itos = {i: t for t, i in stoi.items()}
    return stoi, itos
