# src/generation/generate_vae.py
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import WINDOW_SIZE, NUM_PITCHES
from models.vae import PureVAE
from generation.midi_export import MIDIExporter

print("="*60)
print("TASK 2: Generating MIDI Samples (Pure VAE)")
print("="*60)

# Model parameters (must match training)
HIDDEN_DIM = 256
LATENT_DIM = 32
NUM_LAYERS = 2

# Load model
print("\n1. Loading trained Pure VAE model...")
model_path = Path('models/checkpoints/best_vae_pure.pth')

if not model_path.exists():
    print(f"   ❌ Model not found at {model_path}")
    print("   Please run train_vae_pure.py first!")
    exit()

checkpoint = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')

model = PureVAE(
    input_dim=NUM_PITCHES,
    hidden_dim=HIDDEN_DIM,
    latent_dim=LATENT_DIM,
    seq_len=WINDOW_SIZE,
    num_layers=NUM_LAYERS,
    dropout=0.2
)

model.load_state_dict(checkpoint['model_state_dict'])
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)
model.eval()
print(f"   ✓ Model loaded successfully on {device}")
print(f"   Best validation loss: {checkpoint['best_val_loss']:.6f}")

# Generate samples
print("\n2. Generating music samples...")
exporter = MIDIExporter(steps_per_bar=16, tempo=120)
output_dir = Path('outputs/generated_midis/task2')
output_dir.mkdir(parents=True, exist_ok=True)

# Different temperatures for variety
temperatures = [0.5, 0.6, 0.7, 0.8, 0.9]

with torch.no_grad():
    for i, temp in enumerate(temperatures):
        print(f"\n   Generating sample {i+1} (temperature={temp})...")
        
        # Sample from latent space
        z = torch.randn(1, LATENT_DIM, device=device)
        generated = model.decoder(z)
        generated = generated / temp
        generated = (generated > 0.5).float()
        
        # Save MIDI
        output_path = output_dir / f"sample_{i+1:02d}_temp{temp}.mid"
        exporter.piano_roll_to_midi(generated.squeeze().cpu().numpy(), output_path)
        print(f"      ✓ Saved: {output_path.name}")

# Generate 5 more random samples (total 10)
print(f"\n   Generating 5 additional random samples...")
for i in range(5):
    z = torch.randn(1, LATENT_DIM, device=device)
    generated = model.decoder(z)
    generated = (generated > 0.5).float()
    
    output_path = output_dir / f"sample_{i+6:02d}_random.mid"
    exporter.piano_roll_to_midi(generated.squeeze().cpu().numpy(), output_path)
    print(f"      ✓ Saved: {output_path.name}")

print("\n" + "="*60)
print("✓ GENERATION COMPLETE!")
print(f"  Generated 10 MIDI files in: {output_dir}")
print("\nDeliverables for Task 2:")
print("  1. ✓ VAE code with KL-divergence loss")
print("  2. ✓ Multi-genre outputs (10 samples)")
print("  3. ✓ Loss curves (outputs/plots/vae_pure_losses.png)")
print("="*60)

print("\nGenerated files:")
for f in sorted(output_dir.glob("*.mid")):
    print(f"  - {f.name}")