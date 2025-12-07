from dataclasses import dataclass

@dataclass
class LMConfig:
    vocab_size: int = 46  # Default, will be updated from vocab
    emb_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    seq_len: int = 120
