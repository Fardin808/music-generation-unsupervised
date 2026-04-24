# src/training/train_ae.py (20,000 windows version)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, WINDOW_SIZE, NUM_PITCHES

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

print("="*60)
print("TASK 1: LSTM Autoencoder Training (20,000 Windows)")
print("="*60)

# ============ HYPERPARAMETERS FOR 20,000 WINDOWS ============
INPUT_DIM = NUM_PITCHES      # 88
HIDDEN_DIM = 256             # Good quality
LATENT_DIM = 64              # Good expressiveness
SEQ_LEN = WINDOW_SIZE        # 256
NUM_LAYERS = 2               # Deeper = better
DROPOUT = 0.2
BATCH_SIZE = 64
EPOCHS = 20                  # 20 epochs for 20k windows
LEARNING_RATE = 0.001
MAX_WINDOWS = 10000          # ← USING 10,000 WINDOWS

print(f"\n📊 Hyperparameters:")
print(f"   Hidden dim: {HIDDEN_DIM}")
print(f"   Latent dim: {LATENT_DIM}")
print(f"   Layers: {NUM_LAYERS}")
print(f"   Epochs: {EPOCHS}")
print(f"   Training windows: {MAX_WINDOWS}")
print(f"   Estimated time: 2-3 hours on CPU")

# Load data
print("\n1. Loading data...")
window_files = list(PROCESSED_DIR.glob("*.npy"))
print(f"   Found {len(window_files)} total windows")

# Use 20,000 windows
if len(window_files) > MAX_WINDOWS:
    window_files = random.sample(window_files, MAX_WINDOWS)
    print(f"   Using {MAX_WINDOWS} windows for training")
else:
    print(f"   Using all {len(window_files)} windows")

# Load windows
all_windows = []
for f in tqdm(window_files, desc="   Loading"):
    window = np.load(f)
    all_windows.append(window)

X = np.array(all_windows)
print(f"   Data shape: {X.shape}")

# Convert to tensor
X_tensor = torch.FloatTensor(X)

# Train/val split (85% train, 15% val)
val_size = int(len(X_tensor) * 0.15)
train_size = len(X_tensor) - val_size
indices = np.random.permutation(len(X_tensor))
X_train = X_tensor[indices[:train_size]]
X_val = X_tensor[indices[train_size:]]

# Create dataloaders
train_dataset = TensorDataset(X_train, X_train)
val_dataset = TensorDataset(X_val, X_val)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"   Train samples: {train_size}, Val samples: {val_size}")
print(f"   Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

# Create model
print("\n2. Creating Autoencoder model...")

from models.autoencoder import LSTMEncoderDecoder

model = LSTMEncoderDecoder(
    input_dim=INPUT_DIM,
    hidden_dim=HIDDEN_DIM,
    latent_dim=LATENT_DIM,
    seq_len=SEQ_LEN,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
)

total_params = sum(p.numel() for p in model.parameters())
print(f"   Total parameters: {total_params:,}")
print(f"   Memory usage: ~{total_params * 4 / 1024 / 1024:.1f} MB")

# Training setup
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

print(f"   Using device: {device}")
if device == 'cpu':
    print("   Running on CPU - estimated time: 2-3 hours")

# Training loop
print("\n3. Training Autoencoder...")
print("="*60)

train_losses = []
val_losses = []
best_val_loss = float('inf')
patience_counter = 0
early_stop_patience = 8

for epoch in range(1, EPOCHS + 1):
    # Training
    model.train()
    train_loss = 0
    for data, target in train_loader:
        data = data.to(device)
        target = target.to(device)
        
        optimizer.zero_grad()
        output, _ = model(data)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss = train_loss / len(train_loader)
    train_losses.append(train_loss)
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for data, target in val_loader:
            data = data.to(device)
            target = target.to(device)
            output, _ = model(data)
            loss = criterion(output, target)
            val_loss += loss.item()
    
    val_loss = val_loss / len(val_loader)
    val_losses.append(val_loss)
    
    # Learning rate scheduling
    scheduler.step(val_loss)
    
    # Print progress
    print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        save_path = Path('models/checkpoints/best_autoencoder.pth')
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss
        }, save_path)
        print(f"   ✓ Model improved! (Loss: {best_val_loss:.6f})")
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            print(f"\n   Early stopping at epoch {epoch}")
            break

print("="*60)
print(f"Training complete! Best val loss: {best_val_loss:.6f}")

# Plot loss curves
print("\n4. Plotting loss curves...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss curve
axes[0].plot(train_losses, label='Train Loss', linewidth=2, color='blue')
axes[0].plot(val_losses, label='Validation Loss', linewidth=2, color='red')
axes[0].axhline(y=best_val_loss, color='green', linestyle='--', label=f'Best: {best_val_loss:.4f}')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (BCE)')
axes[0].set_title('LSTM Autoencoder - Reconstruction Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Zoomed view
start_idx = max(0, len(train_losses) // 5 * 4)
axes[1].plot(train_losses[start_idx:], label='Train Loss', linewidth=2, color='blue')
axes[1].plot(val_losses[start_idx:], label='Validation Loss', linewidth=2, color='red')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss (BCE)')
axes[1].set_title('Loss Curves (Last 20%)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = Path('outputs/plots/ae_loss_curve.png')
plot_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"   Loss curves saved to {plot_path}")

# Save final model
final_path = Path('models/checkpoints/final_autoencoder.pth')
torch.save({
    'model_state_dict': model.state_dict(),
    'train_losses': train_losses,
    'val_losses': val_losses,
    'best_val_loss': best_val_loss,
    'hyperparameters': {
        'hidden_dim': HIDDEN_DIM,
        'latent_dim': LATENT_DIM,
        'num_layers': NUM_LAYERS,
        'dropout': DROPOUT,
        'windows': MAX_WINDOWS,
        'epochs': epoch
    }
}, final_path)
print(f"   Final model saved to {final_path}")

print("\n" + "="*60)
print("✓ TASK 1 TRAINING COMPLETE!")
print(f"  Windows used: {MAX_WINDOWS}")
print(f"  Best validation loss: {best_val_loss:.6f}")
print(f"  Total epochs: {epoch}")
print("\n  Next: python src/generation/generate_music.py")
print("="*60)