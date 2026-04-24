# src/preprocessing/create_balanced_dataset.py
import json
import numpy as np
import random
from pathlib import Path
from collections import Counter
import shutil
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, LMD_MATCHED_DIR

def create_balanced_dataset(genre_mapping_path, samples_per_genre=2000):
    """Create balanced dataset with real genre labels"""
    
    with open(genre_mapping_path, 'r') as f:
        genre_map = json.load(f)
    
    # Group files by genre
    genre_files = {genre: [] for genre in ['classical', 'jazz', 'rock', 'pop', 'electronic']}
    
    for file_path, genre in genre_map.items():
        if genre in genre_files:
            genre_files[genre].append(Path(file_path))
    
    # Print available counts
    print("Available files per genre:")
    for genre, files in genre_files.items():
        print(f"  {genre}: {len(files)} files")
    
    # Take balanced subset
    balanced_files = []
    genre_labels = []
    
    for genre, files in genre_files.items():
        if len(files) > samples_per_genre:
            selected = random.sample(files, samples_per_genre)
        else:
            selected = files
            print(f"  Warning: Only {len(files)} files for {genre} (need {samples_per_genre})")
        
        balanced_files.extend(selected)
        genre_labels.extend([genre] * len(selected))
    
    # Save balanced file list
    output_data = {
        'file_paths': [str(f) for f in balanced_files],
        'genres': genre_labels
    }
    
    output_path = PROCESSED_DIR / 'balanced_dataset.json'
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Balanced dataset created: {len(balanced_files)} total files")
    print(f"  {samples_per_genre} samples per genre (where available)")
    
    return balanced_files, genre_labels

if __name__ == "__main__":
    genre_mapping_path = PROCESSED_DIR / 'genre_mapping.json'
    if not genre_mapping_path.exists():
        print("❌ Run extract_genres.py first!")
    else:
        create_balanced_dataset(genre_mapping_path, samples_per_genre=2000)