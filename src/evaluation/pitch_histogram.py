# src/evaluation/pitch_histogram.py
import numpy as np
import pretty_midi
from pathlib import Path
import matplotlib.pyplot as plt
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import MIDI_PITCH_MIN


class PitchHistogramEvaluator:
    """
    Pitch Histogram Similarity
    H(p,q) = Σ|pi - qi| for i = 1 to 12 (pitch classes)
    """
    
    def __init__(self):
        self.pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    
    def get_pitch_class_histogram(self, piano_roll):
        """Convert piano roll to 12-bin pitch class histogram"""
        if piano_roll.ndim == 2:
            if piano_roll.shape[0] > piano_roll.shape[1]:
                piano_roll = piano_roll.T
        
        # Get active pitches
        active_pitches = np.where(piano_roll > 0.5)[0]
        
        # Convert to pitch class (0-11)
        pitch_classes = [(p + MIDI_PITCH_MIN) % 12 for p in active_pitches]
        
        # Create histogram
        hist = np.zeros(12)
        for pc in pitch_classes:
            hist[pc] += 1
        
        # Normalize
        if np.sum(hist) > 0:
            hist = hist / np.sum(hist)
        
        return hist
    
    def calculate_similarity(self, piano_roll1, piano_roll2):
        """
        Calculate pitch histogram similarity between two samples
        Lower value = more similar
        """
        hist1 = self.get_pitch_class_histogram(piano_roll1)
        hist2 = self.get_pitch_class_histogram(piano_roll2)
        return np.sum(np.abs(hist1 - hist2))
    
    def calculate_task_internal_similarity(self, samples_dir, num_samples=5):
        """
        Calculate average pitch histogram similarity within a task
        Lower value = more diverse pitch usage
        """
        piano_rolls = self._load_piano_rolls(samples_dir, num_samples)
        
        if len(piano_rolls) < 2:
            return 0.0
        
        similarities = []
        for i in range(len(piano_rolls)):
            for j in range(i+1, len(piano_rolls)):
                sim = self.calculate_similarity(piano_rolls[i], piano_rolls[j])
                similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _load_piano_rolls(self, samples_dir, num_samples):
        """Load piano rolls from MIDI files"""
        piano_rolls = []
        
        for midi_file in sorted(Path(samples_dir).glob("*.mid"))[:num_samples]:
            try:
                pm = pretty_midi.PrettyMIDI(str(midi_file))
                piano_roll = pm.get_piano_roll(fs=16)
                piano_roll = (piano_roll > 0).astype(np.float32)
                
                if piano_roll.shape[0] > piano_roll.shape[1]:
                    piano_roll = piano_roll.T
                if piano_roll.shape[0] > 256:
                    piano_roll = piano_roll[:256, :]
                
                piano_rolls.append(piano_roll)
            except Exception as e:
                print(f"Error loading {midi_file}: {e}")
        
        return piano_rolls
    
    def plot_histogram(self, piano_roll, title="Pitch Class Histogram", save_path=None):
        """Plot pitch class histogram"""
        hist = self.get_pitch_class_histogram(piano_roll)
        
        plt.figure(figsize=(10, 5))
        plt.bar(self.pitch_classes, hist, color='steelblue', edgecolor='black')
        plt.xlabel('Pitch Class')
        plt.ylabel('Frequency')
        plt.title(title)
        plt.ylim(0, max(hist) * 1.2 if max(hist) > 0 else 0.3)
        plt.grid(axis='y', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Histogram saved to {save_path}")
        
        plt.show()
        return hist
    
    def compare_tasks(self, task1_dir, task2_dir, save_dir='outputs/plots'):
        """Compare pitch histograms between Task 1 and Task 2"""
        # Load samples
        task1_rolls = self._load_piano_rolls(task1_dir, 5)
        task2_rolls = self._load_piano_rolls(task2_dir, 5)
        
        # Average histograms
        hist1 = np.zeros(12)
        for roll in task1_rolls:
            hist1 += self.get_pitch_class_histogram(roll)
        hist1 /= len(task1_rolls) if task1_rolls else 1
        
        hist2 = np.zeros(12)
        for roll in task2_rolls:
            hist2 += self.get_pitch_class_histogram(roll)
        hist2 /= len(task2_rolls) if task2_rolls else 1
        
        # Plot comparison
        x = np.arange(len(self.pitch_classes))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width/2, hist1, width, label='Task 1 (AE)', color='blue', alpha=0.7)
        ax.bar(x + width/2, hist2, width, label='Task 2 (VAE)', color='orange', alpha=0.7)
        
        ax.set_xlabel('Pitch Class')
        ax.set_ylabel('Frequency')
        ax.set_title('Pitch Class Histogram Comparison: Task 1 vs Task 2')
        ax.set_xticks(x)
        ax.set_xticklabels(self.pitch_classes)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        save_path = Path(save_dir) / 'pitch_histogram_comparison.png'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"✓ Histogram comparison saved to {save_path}")
        
        # Calculate similarity scores
        task1_internal_sim = self.calculate_task_internal_similarity(task1_dir)
        task2_internal_sim = self.calculate_task_internal_similarity(task2_dir)
        
        return {
            'task1_histogram': hist1,
            'task2_histogram': hist2,
            'task1_internal_similarity': task1_internal_sim,
            'task2_internal_similarity': task2_internal_sim
        }