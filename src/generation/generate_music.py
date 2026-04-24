# src/generation/generate_music.py (IMPROVED VERSION)
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import WINDOW_SIZE, NUM_PITCHES
from models.autoencoder import LSTMEncoderDecoder
from generation.midi_export import MIDIExporter

print("="*60)
print("TASK 1: Generating Improved MIDI Samples")
print("="*60)

# Load the improved model
print("\n1. Loading trained model...")
model_path = Path('models/checkpoints/best_autoencoder_improved.pth')

if not model_path.exists():
    # Fallback to old model if improved doesn't exist
    model_path = Path('models/checkpoints/best_autoencoder.pth')
    print("   Improved model not found, using standard model...")

if not model_path.exists():
    print(f"   ❌ No model found! Please run train_ae.py first.")
    exit()

checkpoint = torch.load(model_path, map_location='cpu')

# Create model (must match training architecture)
model = LSTMEncoderDecoder(
    input_dim=NUM_PITCHES,
    hidden_dim=256,      # Must match training
    latent_dim=64,       # Must match training
    seq_len=WINDOW_SIZE,
    num_layers=2,        # Must match training
    dropout=0.2
)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"   ✓ Model loaded successfully")
if 'best_val_loss' in checkpoint:
    print(f"   Best validation loss: {checkpoint['best_val_loss']:.6f}")

# Generate multiple samples with different temperatures
print("\n2. Generating improved music samples...")
exporter = MIDIExporter(steps_per_bar=16, tempo=120)
output_dir = Path('outputs/generated_midis/task1_improved')
output_dir.mkdir(parents=True, exist_ok=True)

# Generate samples with different temperatures for variety
temperatures = [0.5, 0.6, 0.7, 0.8, 0.9]  # Low temp = structured, High temp = creative

all_samples = []

with torch.no_grad():
    for temp_idx, temp in enumerate(temperatures):
        print(f"\n   Generating sample with temperature: {temp}")
        
        # Generate 1 sample per temperature (5 total)
        z = torch.randn(1, 64)  # latent_dim=64
        generated = model.decode(z)
        generated = generated / temp
        generated = (generated > 0.5).float()
        
        # Save MIDI
        output_path = output_dir / f"improved_sample_temp{temp}_{temp_idx+1:02d}.mid"
        exporter.piano_roll_to_midi(generated.squeeze().numpy(), output_path)
        print(f"      ✓ Saved: {output_path.name}")
        all_samples.append(output_path)

# Generate 5 additional random samples (total 10)
print(f"\n   Generating 5 additional random samples...")
for i in range(5):
    z = torch.randn(1, 64)
    temp = 0.7  # balanced temperature
    generated = model.decode(z)
    generated = generated / temp
    generated = (generated > 0.5).float()
    
    output_path = output_dir / f"improved_sample_random_{i+1:02d}.mid"
    exporter.piano_roll_to_midi(generated.squeeze().numpy(), output_path)
    print(f"      ✓ Saved: {output_path.name}")
    all_samples.append(output_path)

print("\n" + "="*60)
print("✓ GENERATION COMPLETE!")
print(f"  Generated {len(all_samples)} MIDI files in: {output_dir}")
print("\n  Temperature guide:")
print("    - Low (0.5): More structured, repetitive")
print("    - Medium (0.7): Balanced, musical")
print("    - High (0.9): More creative, varied")
print("="*60)

# List all generated files
print("\nGenerated files:")
for f in sorted(output_dir.glob("*.mid")):
    print(f"  - {f.name}")