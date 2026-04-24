# src/evaluation/metrics.py
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from evaluation.pitch_histogram import PitchHistogramEvaluator
from evaluation.rhythm_score import RhythmEvaluator
from evaluation.repetition_ratio import RepetitionEvaluator


class MusicEvaluator:
    """Complete evaluation suite for music generation"""
    
    def __init__(self):
        self.pitch_evaluator = PitchHistogramEvaluator()
        self.rhythm_evaluator = RhythmEvaluator()
        self.repetition_evaluator = RepetitionEvaluator()
    
    def evaluate_all(self, task1_dir, task2_dir):
        """Run all evaluations and return complete comparison"""
        
        print("="*60)
        print("COMPLETE EVALUATION: Task 1 vs Task 2")
        print("="*60)
        
        # 1. Pitch Histogram Analysis
        print("\n" + "="*40)
        print("1. PITCH HISTOGRAM ANALYSIS")
        print("="*40)
        
        pitch_results = self.pitch_evaluator.compare_tasks(task1_dir, task2_dir)
        
        # 2. Rhythm Diversity
        print("\n" + "="*40)
        print("2. RHYTHM DIVERSITY SCORE")
        print("="*40)
        print("Formula: D_rhythm = #unique_durations / #total_notes")
        
        rhythm_results = self.rhythm_evaluator.compare_tasks(task1_dir, task2_dir)
        
        # 3. Repetition Ratio
        print("\n" + "="*40)
        print("3. REPETITION RATIO")
        print("="*40)
        print("Formula: R = #repeated_patterns / #total_patterns")
        
        repetition_results = self.repetition_evaluator.compare_tasks(task1_dir, task2_dir)
        
        # Final Comparison Table
        print("\n" + "="*60)
        print("FINAL METRICS COMPARISON TABLE")
        print("="*60)
        
        print(f"\n{'Metric':<35} {'Task 1 (AE)':<15} {'Task 2 (VAE)':<15}")
        print("-"*65)
        print(f"{'Pitch Histogram Similarity (↓ better)':<35} {pitch_results['task1_internal_similarity']:<15.4f} {pitch_results['task2_internal_similarity']:<15.4f}")
        print(f"{'Rhythm Diversity Score (↑ better)':<35} {rhythm_results['task1_rhythm_diversity']:<15.4f} {rhythm_results['task2_rhythm_diversity']:<15.4f}")
        print(f"{'Repetition Ratio (↓ better)':<35} {repetition_results['task1_repetition']:<15.4f} {repetition_results['task2_repetition']:<15.4f}")
        
        # Winner summary
        print("\n" + "="*60)
        print("WINNER SUMMARY")
        print("="*60)
        
        pitch_winner = "Task 1" if pitch_results['task1_internal_similarity'] < pitch_results['task2_internal_similarity'] else "Task 2"
        rhythm_winner = "Task 1" if rhythm_results['task1_rhythm_diversity'] > rhythm_results['task2_rhythm_diversity'] else "Task 2"
        repetition_winner = "Task 1" if repetition_results['task1_repetition'] < repetition_results['task2_repetition'] else "Task 2"
        
        print(f"  Pitch Diversity:     {pitch_winner}")
        print(f"  Rhythm Diversity:   {rhythm_winner}")
        print(f"  Repetition (less):  {repetition_winner}")
        
        return {
            'pitch': pitch_results,
            'rhythm': rhythm_results,
            'repetition': repetition_results
        }


def compare_task1_task2_metrics():
    """Main function to compare Task 1 and Task 2"""
    
    # Find sample directories
    task1_dir = Path('outputs/generated_midis/task1_improved')
    task2_dir = Path('outputs/generated_midis/task2')
    
    if not task1_dir.exists():
        task1_dir = Path('outputs/generated_midis/task1')
    
    if not task1_dir.exists():
        print(" Task 1 samples not found!")
        print("Please generate samples first:")
        print("  python src/generation/generate_music.py")
        return None
    
    if not task2_dir.exists():
        print(" Task 2 samples not found!")
        print("Please generate samples first:")
        print("  python src/generation/generate_vae.py")
        return None
    
    print(f"\n📁 Task 1 samples: {task1_dir}")
    print(f"📁 Task 2 samples: {task2_dir}")
    
    # Run evaluation
    evaluator = MusicEvaluator()
    results = evaluator.evaluate_all(task1_dir, task2_dir)
    
    print("\n" + "="*60)
    print(" Evaluation complete! Add these results to your report.")
    print("="*60)
    
    return results


if __name__ == "__main__":
    compare_task1_task2_metrics()