# src/rlhf/train_reward_model.py
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import pretty_midi

sys.path.append(str(Path(__file__).parent.parent))
from config import NUM_PITCHES, PROCESSED_DIR
from rlhf.reward_model import RewardModel


def load_survey_data(excel_path, sample_files):
    """
    Load survey ratings and corresponding piano rolls
    
    Args:
        excel_path: Path to Excel file with ratings
        sample_files: List of MIDI file paths (Sample1 to Sample10)
    """
    # Load ratings
    df = pd.read_excel(excel_path)
    
    ratings = []
    piano_rolls = []
    
    print(f"   Loading {len(sample_files)} MIDI files...")
    
    for i in range(1, 11):
        sample_col = f'Sample{i}'
        sample_ratings = df[sample_col].values
        avg_rating = np.mean(sample_ratings)
        ratings.append(avg_rating)
        
        # Load MIDI file
        midi_path = sample_files[i-1]
        
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            
            # Get full piano roll (all 128 MIDI notes)
            piano_roll_full = pm.get_piano_roll(fs=16)
            
            # Restrict to 88 notes (MIDI 21-108)
            # Shape becomes (88, time)
            if piano_roll_full.shape[0] >= 109:
                piano_roll = piano_roll_full[21:109, :]
            else:
                # If MIDI has fewer pitches, pad
                piano_roll = np.zeros((88, piano_roll_full.shape[1]))
                max_pitch = min(piano_roll_full.shape[0], 109)
                piano_roll[21:max_pitch, :] = piano_roll_full[21:max_pitch, :]
            
            # Transpose to (time, 88)
            piano_roll = piano_roll.T
            
            # Fix shape to (256, 88)
            if piano_roll.shape[0] < 256:
                pad = np.zeros((256 - piano_roll.shape[0], 88))
                piano_roll = np.vstack([piano_roll, pad])
            elif piano_roll.shape[0] > 256:
                piano_roll = piano_roll[:256, :]
            
            # Ensure shape is exactly (256, 88)
            if piano_roll.shape[1] != 88:
                # Pad or trim pitches if needed
                if piano_roll.shape[1] < 88:
                    pad = np.zeros((piano_roll.shape[0], 88 - piano_roll.shape[1]))
                    piano_roll = np.hstack([piano_roll, pad])
                else:
                    piano_roll = piano_roll[:, :88]
            
            piano_rolls.append(piano_roll)
            
        except Exception as e:
            print(f"   Warning: Could not load {midi_path.name}: {e}")
            # Create dummy piano roll
            piano_rolls.append(np.zeros((256, 88)))
    
    return np.array(piano_rolls), np.array(ratings)


def train_reward_model():
    print("="*60)
    print("TRAINING REWARD MODEL FROM SURVEY DATA")
    print("="*60)
    
    # Path to survey Excel file
    excel_path = Path('data/survey_responses.xlsx')
    
    # Paths to your Task 1 samples (the ones used in survey)
    sample_files = list(Path('outputs/generated_midis/task1_improved').glob("*.mid"))
    if not sample_files:
        sample_files = list(Path('outputs/generated_midis/task1').glob("*.mid"))
    
    sample_files = sorted(sample_files)[:10]  # First 10 samples
    
    if not sample_files:
        print("❌ No sample MIDI files found!")
        return
    
    print(f"\n📊 Loading survey data...")
    print(f"   Excel file: {excel_path}")
    print(f"   {len(sample_files)} samples found")
    
    # Load data
    piano_rolls, ratings = load_survey_data(excel_path, sample_files)
    
    # Convert ratings to float and ensure correct shape
    ratings = np.array(ratings, dtype=np.float32)
    
    print(f"\n📊 Survey Statistics:")
    print(f"   Total participants: {len(pd.read_excel(excel_path))}")
    print(f"   Samples rated: {len(piano_rolls)}")
    print(f"   Piano roll shape: {piano_rolls[0].shape}")
    print(f"   Average ratings: {[f'{r:.2f}' for r in ratings]}")
    print(f"   Overall average: {np.mean(ratings):.2f}/5")
    
    # Prepare training data
    X = torch.FloatTensor(piano_rolls)
    y = torch.FloatTensor(ratings).unsqueeze(1)
    
    print(f"   X shape: {X.shape}")
    print(f"   y shape: {y.shape}")
    
    # Split train/val
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    print(f"   Train samples: {len(X_train)}, Val samples: {len(X_val)}")
    
    # Create model
    print("\n🤖 Creating Reward Model...")
    model = RewardModel(input_dim=88, hidden_dim=128)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training
    print("\n📈 Training Reward Model...")
    print("-"*40)
    
    for epoch in range(100):
        # Forward
        output = model(X_train)
        loss = criterion(output, y_train)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            with torch.no_grad():
                val_output = model(X_val)
                val_loss = criterion(val_output, y_val)
            print(f"Epoch {epoch:3d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")
    
    # Save model
    save_path = Path('models/checkpoints/reward_model.pth')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    
    print("\n" + "="*60)
    print("✓ REWARD MODEL TRAINED AND SAVED!")
    print(f"  Model saved to: {save_path}")
    
    # Test prediction
    print("\n📊 Sample Predictions:")
    with torch.no_grad():
        for i in range(min(3, len(X_val))):
            pred = model(X_val[i:i+1]).item()
            actual = y_val[i].item()
            print(f"   Sample {i+1}: Predicted={pred:.2f} | Actual={actual:.2f}")
    
    return model


if __name__ == "__main__":
    train_reward_model()