import torch
import torch.nn as nn
import time
from tqdm import tqdm 
def iterate_epoch(model, dataloader, criterion, optimizer, device, train=True, grad_clip=1.0):
    model.train(train)
    total_loss, steps = 0.0, 0
    
    vocab_size = model.fc.out_features

    for xb, yb in tqdm(dataloader):
        xb = xb.to(device)
        yb = yb.to(device)

        logits, _ = model(xb)
        loss = criterion(logits.reshape(-1, vocab_size), yb.reshape(-1))

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        steps += 1
    return total_loss / max(steps, 1)

def train_model(model, train_dl, val_dl, epochs, lr, device, save_path=None):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    train_losses, val_losses = [], []
    start = time.time()
    
    print(f"Starting training on {device}...")
    
    for epoch in range(1, epochs+1):
        tr = iterate_epoch(model, train_dl, criterion, optimizer, device, train=True)
        vl = iterate_epoch(model, val_dl, criterion, optimizer, device, train=False)
        train_losses.append(tr)
        val_losses.append(vl)
        print(f"[Epoch {epoch:02d}] train={tr:.3f} | val={vl:.3f}")
    
    elapsed = time.time() - start
    print(f"Training finished in {elapsed:.1f}s")
    
    if save_path:
        torch.save({
            'model_state_dict': model.state_dict(),
            # Config should be saved separately or passed in
        }, save_path)
        print(f"Model saved to {save_path}")
        
    return train_losses, val_losses
