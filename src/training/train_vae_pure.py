# src/training/train_vae_pure.py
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

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).parent.parent))
    from config import PROCESSED_DIR, WINDOW_SIZE, NUM_PITCHES
    from models.vae import PureVAE

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    print("="*60)
    print("TASK 2: Pure VAE Training (No Genre Conditioning)")
    print("="*60)
 
    # Hyperparameters
    INPUT_DIM = NUM_PITCHES
    HIDDEN_DIM = 256
    LATENT_DIM = 32  # Smaller latent space = better for VAE
    SEQ_LEN = WINDOW_SIZE
    NUM_LAYERS = 2
    DROPOUT = 0.2
    BATCH_SIZE = 128
    EPOCHS = 40
    LEARNING_RATE = 0.0005  # Lower LR for stability
    MAX_WINDOWS = 30000
    
    # KL Annealing
    KL_ANNEALING_EPOCHS = 20
    KL_BETA_MAX = 0.5  # Lower beta = focus on reconstruction

    print(f"\n📊 Hyperparameters:")
    print(f"   Hidden dim: {HIDDEN_DIM}")
    print(f"   Latent dim: {LATENT_DIM}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Beta max: {KL_BETA_MAX}")

    # Load data
    print("\n1. Loading data...")
    window_files = list(PROCESSED_DIR.glob("*.npy"))
    print(f"   Found {len(window_files)} total windows")

    if len(window_files) > MAX_WINDOWS:
        window_files = random.sample(window_files, MAX_WINDOWS)
        print(f"   Using {MAX_WINDOWS} windows for training")

    all_windows = []
    for f in tqdm(window_files, desc="   Loading"):
        all_windows.append(np.load(f))

    X = np.array(all_windows)
    print(f"   Data shape: {X.shape}")

    X_tensor = torch.FloatTensor(X)

    val_size = int(len(X_tensor) * 0.15)
    train_size = len(X_tensor) - val_size
    indices = np.random.permutation(len(X_tensor))
    X_train = X_tensor[indices[:train_size]]
    X_val = X_tensor[indices[train_size:]]

    train_dataset = TensorDataset(X_train, X_train)
    val_dataset = TensorDataset(X_val, X_val)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"   Train samples: {train_size}, Val samples: {val_size}")

    # Create model
    print("\n2. Creating Pure VAE model...")
    model = PureVAE(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        seq_len=SEQ_LEN,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    print(f"   Using device: {device}")

    # Training loop
    print("\n3. Training Pure VAE...")
    print("="*60)

    train_losses = []
    val_losses = []
    train_recon_losses = []
    train_kl_losses = []
    best_val_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        if epoch <= KL_ANNEALING_EPOCHS:
            beta = KL_BETA_MAX * (epoch / KL_ANNEALING_EPOCHS)
        else:
            beta = KL_BETA_MAX

        model.train()
        train_loss = 0
        train_recon = 0
        train_kl = 0

        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output, mu, logvar, _ = model(data)

            recon_loss = criterion(output, target)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kl_loss = kl_loss / data.size(0)

            loss = recon_loss + beta * kl_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_recon += recon_loss.item()
            train_kl += kl_loss.item()

        train_loss = train_loss / len(train_loader)
        train_recon = train_recon / len(train_loader)
        train_kl = train_kl / len(train_loader)

        train_losses.append(train_loss)
        train_recon_losses.append(train_recon)
        train_kl_losses.append(train_kl)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device)
                target = target.to(device)
                output, mu, logvar, _ = model(data)
                recon_loss = criterion(output, target)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                kl_loss = kl_loss / data.size(0)
                loss = recon_loss + beta * kl_loss
                val_loss += loss.item()

        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = Path('models/checkpoints/best_vae_pure.pth')
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_val_loss': best_val_loss
            }, save_path)

        print(f"Epoch {epoch:2d}/{EPOCHS} | Beta: {beta:.3f} | Loss: {train_loss:.4f} | Recon: {train_recon:.4f} | KL: {train_kl:.6f} | Val: {val_loss:.4f}")

    print("="*60)
    print(f"Training complete! Best val loss: {best_val_loss:.6f}")

    # Plot results
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(train_losses, label='Train')
    axes[0].plot(val_losses, label='Val')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    
    axes[1].plot(train_recon_losses, color='green')
    axes[1].set_title('Reconstruction Loss')
    
    axes[2].plot(train_kl_losses, color='orange')
    axes[2].set_title('KL Divergence')
    
    plt.tight_layout()
    plt.savefig('outputs/plots/vae_pure_losses.png', dpi=150)
    plt.show()
    
    print("\n✓ PURE VAE TRAINING COMPLETE!")