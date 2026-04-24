# src/evaluation/repetition_ratio.py
import numpy as np
import pretty_midi
from pathlib import Path
from collections import Counter
import sys

sys.path.append(str(Path(__file__).parent.parent))


class RepetitionEvaluator:
    """
    Repetition Ratio
    R = #repeated_patterns / #total_patterns
    Lower value = less repetitive (better)
    """
    
    def calculate_repetition(self, piano_roll, pattern_length=8):
        """Calculate repetition ratio for a single sample"""
        if piano_roll.shape[0] < pattern_length * 2:
            return 0.0
        
        patterns = []
        for t in range(0, piano_roll.shape[0] - pattern_length, pattern_length):
            pattern = piano_roll[t:t+pattern_length, :].flatten()
            pattern_str = ''.join([str(int(x)) for x in pattern])
            patterns.append(pattern_str)
        
        if len(patterns) < 2:
            return 0.0
        
        pattern_counts = Counter(patterns)
        repeated = sum(count - 1 for count in pattern_counts.values() if count > 1)
        total_patterns = len(patterns)
        
        return repeated / total_patterns if total_patterns > 0 else 0.0
    
    def evaluate_task(self, samples_dir, num_samples=10):
        """Evaluate repetition ratio for all samples in a task"""
        results = []
        
        for midi_file in sorted(Path(samples_dir).glob("*.mid"))[:num_samples]:
            try:
                pm = pretty_midi.PrettyMIDI(str(midi_file))
                piano_roll = pm.get_piano_roll(fs=16)
                piano_roll = (piano_roll > 0).astype(np.float32)
                
                if piano_roll.shape[0] > piano_roll.shape[1]:
                    piano_roll = piano_roll.T
                if piano_roll.shape[0] > 256:
                    piano_roll = piano_roll[:256, :]
                
                repetition = self.calculate_repetition(piano_roll)
                results.append({
                    'file': midi_file.name,
                    'repetition_ratio': repetition
                })
            except Exception as e:
                print(f"Error evaluating {midi_file}: {e}")
        
        return results
    
    def get_average_repetition(self, samples_dir, num_samples=10):
        """Get average repetition ratio for a task"""
        results = self.evaluate_task(samples_dir, num_samples)
        if not results:
            return 0.0
        return np.mean([r['repetition_ratio'] for r in results])
    
    def compare_tasks(self, task1_dir, task2_dir):
        """Compare repetition ratio between Task 1 and Task 2"""
        task1_avg = self.get_average_repetition(task1_dir)
        task2_avg = self.get_average_repetition(task2_dir)
        
        print(f"\nRepetition Ratio Results:")
        print(f"  Task 1 (AE): {task1_avg:.4f}")
        print(f"  Task 2 (VAE): {task2_avg:.4f}")
        print(f"  (Lower value = less repetitive, better)")
        
        return {
            'task1_repetition': task1_avg,
            'task2_repetition': task2_avg,
            'better': 'Task 1' if task1_avg < task2_avg else 'Task 2'
        }