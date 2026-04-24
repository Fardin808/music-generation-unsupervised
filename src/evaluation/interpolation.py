# src/evaluation/interpolation.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
from config import NUM_PITCHES, WINDOW_SIZE
from models.vae import PureVAE
from generation.midi_export import MIDIExporter

print("="*60)
print("TASK 2: Latent Interpolation Experiment")
print("="*60)

# Load model
model_path = Path('models/checkpoints/best_vae_pure.pth')
checkpoint = torch.load(model_path, map_location='cpu')

model = PureVAE(
    input_dim=NUM_PITCHES,
    hidden_dim=256,
    latent_dim=32,
    seq_len=WINDOW_SIZE,
    num_layers=2,
    dropout=0.2
)

model.load_state_dict(checkpoint['model_state_dict'])
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)
model.eval()

print(f"✓ Model loaded on {device}")

# Perform interpolation
model.eval()
z1 = torch.randn(1, model.latent_dim, device=device)
z2 = torch.randn(1, model.latent_dim, device=device)

alphas = np.linspace(0, 1, 7)
interpolated_samples = []

print(f"\n📊 Interpolating between 2 random latent vectors")
with torch.no_grad():
    for i, alpha in enumerate(alphas):
        z_interp = (1 - alpha) * z1 + alpha * z2
        generated = model.decoder(z_interp)
        generated = (generated > 0.5).float()
        interpolated_samples.append(generated.cpu().numpy()[0])
        print(f"   Step {i+1}/7 (α={alpha:.2f})")

# Visualize
fig, axes = plt.subplots(len(interpolated_samples), 1, figsize=(12, 2*len(interpolated_samples)))
for i, sample in enumerate(interpolated_samples):
    axes[i].imshow(sample.T, aspect='auto', cmap='hot', origin='lower')
    axes[i].set_ylabel(f'α={i/(len(interpolated_samples)-1):.2f}')
    axes[i].set_yticks([])
axes[-1].set_xlabel('Time Steps')
plt.suptitle('Latent Space Interpolation')
plt.tight_layout()
plt.savefig('outputs/plots/latent_interpolation.png', dpi=150)
plt.show()

# Save MIDI files
exporter = MIDIExporter()
output_dir = Path('outputs/generated_midis/task2_interpolation')
output_dir.mkdir(parents=True, exist_ok=True)

for i, sample in enumerate(interpolated_samples):
    output_path = output_dir / f'interpolation_step_{i+1:02d}.mid'
    exporter.piano_roll_to_midi(sample, output_path)

print(f"\nSaved to outputs/plots/latent_interpolation.png")
print(f" Saved 7 MIDI files to outputs/generated_midis/task2_interpolation/")
print("="*60)