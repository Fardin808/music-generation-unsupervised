# src/evaluation/rhythm_score.py
import numpy as np
import pretty_midi
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))


class RhythmEvaluator:
    """
    Rhythm Diversity Score
    D_rhythm = #unique_durations / #total_notes
    Higher value = more diverse rhythms
    """
    
    def calculate_diversity(self, piano_roll):
        """Calculate rhythm diversity score for a single sample"""
        durations = []
        
        for pitch in range(piano_roll.shape[1]):
            note_on = False
            onset_time = 0
            
            for t in range(piano_roll.shape[0]):
                if piano_roll[t, pitch] > 0.5 and not note_on:
                    note_on = True
                    onset_time = t
                elif piano_roll[t, pitch] < 0.5 and note_on:
                    note_on = False
                    duration = t - onset_time
                    if duration > 0:
                        durations.append(duration)
        
        if len(durations) == 0:
            return 0.0
        
        unique_durations = len(set(durations))
        total_notes = len(durations)
        
        return unique_durations / total_notes
    
    def evaluate_task(self, samples_dir, num_samples=10):
        """Evaluate rhythm diversity for all samples in a task"""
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
                
                diversity = self.calculate_diversity(piano_roll)
                results.append({
                    'file': midi_file.name,
                    'rhythm_diversity': diversity
                })
            except Exception as e:
                print(f"Error evaluating {midi_file}: {e}")
        
        return results
    
    def get_average_diversity(self, samples_dir, num_samples=10):
        """Get average rhythm diversity for a task"""
        results = self.evaluate_task(samples_dir, num_samples)
        if not results:
            return 0.0
        return np.mean([r['rhythm_diversity'] for r in results])
    
    def compare_tasks(self, task1_dir, task2_dir):
        """Compare rhythm diversity between Task 1 and Task 2"""
        task1_avg = self.get_average_diversity(task1_dir)
        task2_avg = self.get_average_diversity(task2_dir)
        
        print(f"\nRhythm Diversity Results:")
        print(f"  Task 1 (AE): {task1_avg:.4f}")
        print(f"  Task 2 (VAE): {task2_avg:.4f}")
        
        return {
            'task1_rhythm_diversity': task1_avg,
            'task2_rhythm_diversity': task2_avg,
            'better': 'Task 1' if task1_avg > task2_avg else 'Task 2'
        }