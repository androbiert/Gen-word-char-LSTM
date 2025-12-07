import argparse
import os
import torch
import json
from src.config import LMConfig
from src.model import CharLSTM
from src.data import CharDataset, create_dataloaders
from src.trainer import train_model
from src.utils import encode, build_vocab, tokenize_words

def main():
    parser = argparse.ArgumentParser(description="Train LSTM for Text Generation")
    parser.add_argument("--data", type=str, default=None, help="Path to text file")
    parser.add_argument("--level", type=str, choices=["char", "word"], default="char", help="Tokenization level")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--seq_len", type=int, default=120, help="Sequence length")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    args = parser.parse_args()

    # 1. Load Data
    if args.data and os.path.isfile(args.data):
        with open(args.data, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        print("No data file provided. Using default Candide excerpt.")
        text = """ Dans le château de Thunder-ten-tronckh, en Westphalie, vivait un jeune garçon à qui la nature avait donné les mœurs les plus douces. 
Sa physionomie annonçait son âme. Il avait le jugement assez droit, avec l’esprit le plus simple ; c’est, je crois, pour cette raison qu’on le nommait Candide.
Les anciens domestiques de la maison soupçonnaient qu’il était fils de la sœur de monsieur le baron, et d’un bon et honnête gentilhomme du voisinage,
que cette demoiselle ne voulut jamais épouser parce qu’il n’avait pu prouver que soixante et onze quartiers,
et que le reste de son arbre généalogique avait été perdu par l’injure du temps. """

    # 2. Tokenization & Vocab
    if args.level == "word":
        tokens = tokenize_words(text)
        print(f"Word level selected. Total words: {len(tokens)}")
    else:
        tokens = list(text) # Char level
        print(f"Char level selected. Total chars: {len(tokens)}")

    stoi, itos = build_vocab(tokens)
    vocab_size = len(stoi)
    print(f"Vocab size: {vocab_size}")

    # 3. Encode
    if args.level == "word":
        encoded_list = [stoi[t] for t in tokens]
    else:
        encoded_list = encode(text, stoi)
    
    encoded_tensor = torch.tensor(encoded_list, dtype=torch.long)

    # 4. Dataset & DataLoader
    if len(encoded_tensor) <= args.seq_len + 1:
        print(f"Error: Data length ({len(encoded_tensor)}) is too small for seq_len ({args.seq_len}).")
        print("Try reducing --seq_len or providing a larger text file.")
        return

    dataset = CharDataset(encoded_tensor, seq_len=args.seq_len)
    
    if len(dataset) == 0:
        print("Error: Dataset is empty after processing. Reduce seq_len.")
        return

    train_dl, val_dl = create_dataloaders(dataset, batch_size=args.batch_size)
    print(f"Train batches: {len(train_dl)}, Val batches: {len(val_dl)}")

    if len(train_dl) == 0:
        print("Error: Training DataLoader is empty. Reduce batch_size or increase data.")
        return

    # 5. Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharLSTM(vocab_size=vocab_size).to(device)

    # 6. Train
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, "model.pth")
    
    train_model(model, train_dl, val_dl, epochs=args.epochs, lr=args.lr, device=device, save_path=save_path)

    # 7. Save Vocab
    vocab_path = os.path.join(args.save_dir, "vocab.json")
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump({'stoi': stoi, 'itos': itos}, f, ensure_ascii=False, indent=2)
    print(f"Vocab saved to {vocab_path}")


    config = {
        'vocab_size': vocab_size,
        'emb_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.2,
        'level': args.level
    }
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, save_path)
    print("Model updated with config.")

if __name__ == "__main__":
    main()
