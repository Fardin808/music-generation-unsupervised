# src/preprocessing/extract_genres.py
import h5py
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import LMD_MATCHED_DIR, LMD_METADATA_DIR, PROCESSED_DIR

# Genre mapping from MSD tags to our 5 target genres
TAG_TO_GENRE = {
    # Classical
    'classical': 'classical',
    'piano': 'classical',
    'orchestra': 'classical',
    'symphony': 'classical',
    'chamber music': 'classical',
    'baroque': 'classical',
    'romantic': 'classical',
    
    # Jazz
    'jazz': 'jazz',
    'fusion': 'jazz',
    'bebop': 'jazz',
    'swing': 'jazz',
    'blues': 'jazz',
    
    # Rock
    'rock': 'rock',
    'alternative rock': 'rock',
    'hard rock': 'rock',
    'indie rock': 'rock',
    'classic rock': 'rock',
    'punk rock': 'rock',
    
    # Pop
    'pop': 'pop',
    'dance pop': 'pop',
    'europop': 'pop',
    'britpop': 'pop',
    'k-pop': 'pop',
    
    # Electronic
    'electronic': 'electronic',
    'edm': 'electronic',
    'house': 'electronic',
    'techno': 'electronic',
    'trance': 'electronic',
    'dubstep': 'electronic',
    'ambient': 'electronic',
}

def extract_genre_from_h5(h5_path):
    """Extract genre from MSD HDF5 metadata file"""
    try:
        with h5py.File(h5_path, 'r') as f:
            if 'artist_mbtags' in f:
                tags = f['artist_mbtags'][:]
                weights = f['artist_mbtags_weight'][:]
                
                if len(tags) > 0:
                    # Get top 3 tags by weight
                    sorted_indices = np.argsort(weights)[::-1]
                    for idx in sorted_indices[:5]:
                        tag = tags[idx].decode('utf-8').lower()
                        if tag in TAG_TO_GENRE:
                            return TAG_TO_GENRE[tag]
    except Exception as e:
        pass
    return None

def build_genre_mapping(midi_dir, metadata_dir, output_path):
    """Build mapping from MIDI file to genre"""
    midi_files = list(midi_dir.glob("**/*.mid"))
    genre_map = {}
    
    for midi_path in tqdm(midi_files, desc="Extracting genres"):
        md5 = midi_path.stem
        h5_path = metadata_dir / f"{md5}.h5"
        
        if h5_path.exists():
            genre = extract_genre_from_h5(h5_path)
            if genre:
                genre_map[str(midi_path)] = genre
    
    # Save mapping
    with open(output_path, 'w') as f:
        json.dump(genre_map, f, indent=2)
    
    # Print statistics
    from collections import Counter
    genre_counts = Counter(genre_map.values())
    print("\nGenre distribution:")
    for genre, count in genre_counts.items():
        print(f"  {genre}: {count} files")
    
    return genre_map

if __name__ == "__main__":
    # You need to download LMD-matched metadata HDF5 files
    print("="*60)
    print("Extracting Real Genre Labels from LMD-matched")
    print("="*60)
    
    # First, check if metadata exists
    if not LMD_METADATA_DIR.exists():
        print(f"\n❌ Metadata directory not found: {LMD_METADATA_DIR}")
        print("\nPlease download LMD-matched metadata HDF5 files from:")
        print("http://labrosa.ee.columbia.edu/projects/musicscape/lmd.html")
        exit()
    
    output_path = PROCESSED_DIR / 'genre_mapping.json'
    genre_map = build_genre_mapping(LMD_MATCHED_DIR, LMD_METADATA_DIR, output_path)
    
    print(f"\n✓ Genre mapping saved to {output_path}")
    print(f"  Total labeled files: {len(genre_map)}")