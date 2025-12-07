import torch
import torch.nn as nn

class CharLSTM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        # x: (B, T)
        x = self.embed(x)           # (B, T, E)
        out, hidden = self.lstm(x, hidden)  # out: (B, T, H)
        logits = self.fc(out)       # (B, T, V)
        return logits, hidden