# src/preprocessing/preprocess_with_genres.py
import numpy as np
import pretty_midi
from pathlib import Path
from tqdm import tqdm
import json
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, STEPS_PER_BAR, WINDOW_SIZE, NUM_PITCHES, MIDI_PITCH_MIN

class EnhancedPreprocessor:
    def __init__(self, steps_per_bar=16, fps=100):
        self.steps_per_bar = steps_per_bar
        self.fps = fps
    
    def midi_to_piano_roll(self, midi_path, duration_bars=16):
        """Convert MIDI to normalized piano roll"""
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            
            # Get tempo
            tempos = pm.get_tempo_changes()
            tempo = tempos[1][0] if len(tempos[1]) > 0 else 120
            seconds_per_bar = (60.0 / tempo) * 4
            total_duration = duration_bars * seconds_per_bar
            
            # Get piano roll
            time_points = np.array([0, total_duration])
            piano_roll_raw = pm.get_piano_roll(fs=self.fps, times=time_points)
            
            if piano_roll_raw.size == 0:
                return None
            
            # Restrict to pitch range 21-108
            full_piano_roll = np.zeros((NUM_PITCHES, piano_roll_raw.shape[1]))
            for pitch_idx in range(NUM_PITCHES):
                midi_note = MIDI_PITCH_MIN + pitch_idx
                if midi_note < piano_roll_raw.shape[0]:
                    full_piano_roll[pitch_idx, :] = piano_roll_raw[midi_note, :]
            
            # Binary and normalize timing
            binary = (full_piano_roll > 0).astype(np.float32)
            target_steps = duration_bars * self.steps_per_bar
            indices = np.linspace(0, binary.shape[1] - 1, target_steps).astype(int)
            normalized = binary[:, indices].T
            
            return normalized
            
        except Exception as e:
            return None
    
    def process_balanced_dataset(self, balanced_json_path, output_dir):
        """Process all files in balanced dataset"""
        with open(balanced_json_path, 'r') as f:
            data = json.load(f)
        
        file_paths = data['file_paths']
        genres = data['genres']
        
        # Create genre-specific output directories
        for genre in set(genres):
            (output_dir / genre).mkdir(parents=True, exist_ok=True)
        
        all_windows = []
        genre_labels = []
        
        for file_path, genre in tqdm(zip(file_paths, genres), total=len(file_paths)):
            piano_roll = self.midi_to_piano_roll(Path(file_path))
            if piano_roll is not None and piano_roll.shape[0] >= WINDOW_SIZE:
                # Segment into windows
                for start in range(0, piano_roll.shape[0] - WINDOW_SIZE + 1, WINDOW_SIZE // 2):
                    window = piano_roll[start:start + WINDOW_SIZE]
                    if window.shape == (WINDOW_SIZE, NUM_PITCHES):
                        # Save with genre label in filename
                        filename = f"{Path(file_path).stem}_window_{start}.npy"
                        save_path = output_dir / genre / filename
                        np.save(save_path, window)
                        all_windows.append(save_path)
                        genre_labels.append(genre)
        
        # Save metadata
        metadata = {
            'windows': [str(p) for p in all_windows],
            'genres': genre_labels,
            'genre_to_id': {g: i for i, g in enumerate(set(genres))}
        }
        
        with open(output_dir / 'metadata_with_genres.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ Processed {len(all_windows)} windows")
        from collections import Counter
        print(f"  Genre distribution: {Counter(genre_labels)}")
        
        return all_windows, genre_labels

if __name__ == "__main__":
    balanced_json = PROCESSED_DIR / 'balanced_dataset.json'
    if not balanced_json.exists():
        print("❌ Run create_balanced_dataset.py first!")
    else:
        preprocessor = EnhancedPreprocessor()
        preprocessor.process_balanced_dataset(balanced_json, PROCESSED_DIR)