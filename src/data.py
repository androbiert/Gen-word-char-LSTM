import torch
from torch.utils.data import Dataset, DataLoader, Subset

class CharDataset(Dataset):
    def __init__(self, encoded_tensor: torch.Tensor, seq_len: int):
        self.data = encoded_tensor
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + 1 + self.seq_len]
        return x, y

def create_dataloaders(dataset, batch_size, num_workers=0, split_ratio=0.9):
    n = len(dataset)
    n_train = int(split_ratio * n)
    n_val = n - n_train

    indices = torch.randperm(n).tolist()
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, drop_last=True if len(train_ds) > batch_size else False)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, drop_last=False)
    
    return train_dl, val_dl
