# src/training/train_transformer.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import math

sys.path.append(str(Path(__file__).parent.parent))
from models.transformer import TransformerMusicGenerator
from preprocessing.tokenizer import MIDIEventTokenizer


class DenseEventDataset(Dataset):
    """Dataset for dense MIDI events"""
    
    def __init__(self, events_path, tokenizer, seq_length=256):
        with open(events_path, 'r') as f:
            self.events = json.load(f)
        
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.data = []
        
        for events in self.events:
            if len(events) > 10:
                if len(events) > seq_length:
                    events = events[:seq_length]
                self.data.append(events)
        
        print(f"Loaded {len(self.data)} sequences")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        tokens = self.data[idx]
        
        if len(tokens) < self.seq_length:
            tokens = tokens + [0] * (self.seq_length - len(tokens))
        
        return torch.tensor(tokens[:self.seq_length], dtype=torch.long)


def train_dense_transformer():
    print("="*60)
    print("TASK 3: Dense Transformer Training (MIDI Events)")
    print("="*60)
    
    # Hyperparameters
    VOCAB_SIZE = 187
    D_MODEL = 256
    NHEAD = 8
    NUM_LAYERS = 4
    DIM_FEEDFORWARD = 1024
    DROPOUT = 0.1
    BATCH_SIZE = 64
    EPOCHS = 30
    LEARNING_RATE = 0.0003
    SEQ_LENGTH = 256
    
    print(f"\n📊 Hyperparameters:")
    print(f"   Vocabulary size: {VOCAB_SIZE}")
    print(f"   Model dimension: {D_MODEL}")
    print(f"   Layers: {NUM_LAYERS}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Sequence length: {SEQ_LENGTH}")
    
    # Load tokenizer and dataset
    print("\n1. Loading dense event dataset...")
    tokenizer = MIDIEventTokenizer()
    
    dataset_path = Path('data/processed/dense_events.json')
    if not dataset_path.exists():
        print(f"   ❌ Dataset not found. Run create_dense_dataset first!")
        return
    
    dataset = DenseEventDataset(dataset_path, tokenizer, seq_length=SEQ_LENGTH)
    
    # Split train/val
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"   Train samples: {train_size}, Val samples: {val_size}")
    
    # Create model
    print("\n2. Creating Transformer model...")
    model = TransformerMusicGenerator(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_seq_len=SEQ_LENGTH
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    
    print(f"   Using device: {device}")
    
    # Training loop
    print("\n3. Training Transformer on dense events...")
    print("="*60)
    
    train_losses = []
    val_losses = []
    train_perplexities = []
    val_perplexities = []
    best_val_loss = float('inf')
    
    for epoch in range(1, EPOCHS + 1):
        # Training
        model.train()
        train_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            x = batch.to(device)
            input_ids = x[:, :-1]
            target_ids = x[:, 1:]
            
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, VOCAB_SIZE), target_ids.reshape(-1))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss = train_loss / len(train_loader)
        train_losses.append(train_loss)
        train_perplexities.append(math.exp(train_loss))
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch.to(device)
                input_ids = x[:, :-1]
                target_ids = x[:, 1:]
                logits = model(input_ids)
                loss = criterion(logits.reshape(-1, VOCAB_SIZE), target_ids.reshape(-1))
                val_loss += loss.item()
        
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)
        val_perplexities.append(math.exp(val_loss))
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'perplexity': val_perplexities[-1]
            }, 'models/checkpoints/best_transformer_dense.pth')
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train PPL: {train_perplexities[-1]:.2f} | Val Loss: {val_loss:.4f} | Val PPL: {val_perplexities[-1]:.2f}")
    
    print("="*60)
    print(f"Training complete! Best val loss: {best_val_loss:.4f}")
    print(f"Best perplexity: {min(val_perplexities):.2f}")
    
    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(train_losses, label='Train Loss')
    axes[0].plot(val_losses, label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Transformer Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(train_perplexities, label='Train PPL')
    axes[1].plot(val_perplexities, label='Val PPL')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Perplexity')
    axes[1].set_title('Perplexity (Lower is Better)')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('outputs/plots/transformer_dense_training.png', dpi=150)
    plt.show()
    
    print("\n✓ TASK 3 DENSE TRANSFORMER COMPLETE!")
    print("  Next: Generate compositions")


if __name__ == "__main__":
    train_dense_transformer()