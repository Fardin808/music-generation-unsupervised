# src/generation/generate_transformer_dense.py
import torch
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent.parent))
from models.transformer import TransformerMusicGenerator
from preprocessing.tokenizer import MIDIEventTokenizer
from generation.midi_export import MIDIExporter


def generate_dense_compositions():
    print("="*60)
    print("TASK 3: Generating Compositions (Dense Transformer)")
    print("="*60)
    
    # Load model
    checkpoint = torch.load('models/checkpoints/best_transformer_dense.pth', map_location='cpu')
    
    tokenizer = MIDIEventTokenizer()
    
    model = TransformerMusicGenerator(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        max_seq_len=256
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    
    print(f"   Model loaded on {device}")
    print(f"   Best perplexity: {checkpoint['perplexity']:.2f}")
    
    # Generate compositions
    output_dir = Path('outputs/generated_midis/task3_dense')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    temperatures = [0.6, 0.7, 0.8, 0.9, 1.0, 0.65, 0.75, 0.85, 0.95, 0.7]
    
    with torch.no_grad():
        for i, temp in enumerate(temperatures):
            print(f"\nGenerating sample {i+1}/10 (temp={temp})...")
            
            tokens = model.generate(
                start_token=tokenizer.bos_token_id,
                max_length=256,
                temperature=temp,
                device=device
            )
            
            output_path = output_dir / f'transformer_sample_{i+1:02d}.mid'
            tokenizer.events_to_midi(tokens, output_path=output_path)
            print(f"   ✓ Saved: {output_path.name}")
    
    print("\n✓ Generation complete!")


if __name__ == "__main__":
    generate_dense_compositions()