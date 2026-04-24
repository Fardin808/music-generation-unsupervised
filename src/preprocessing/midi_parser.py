# src/preprocessing/midi_parser.py
import pretty_midi
import numpy as np
from pathlib import Path
import warnings
from tqdm import tqdm
import sys

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import NUM_PITCHES, MIDI_PITCH_MIN, STEPS_PER_BAR


class MIDIParser:
    """
    Converts MIDI files to piano rolls with normalized timing.
    Satisfies PDF requirements:
    1. Convert MIDI to piano-roll
    2. Normalize timing resolution (16 steps per bar)
    """
    
    def __init__(self, steps_per_bar=16, fps=100):
        """
        Args:
            steps_per_bar: Number of time steps per bar (PDF: 16 steps per bar)
            fps: Frames per second for initial parsing (higher = better accuracy)
        """
        self.steps_per_bar = steps_per_bar
        self.fps = fps
    
    def load_midi(self, midi_path):
        """Load a MIDI file safely with error handling"""
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            return pm
        except Exception as e:
            warnings.warn(f"Failed to load {midi_path.name}: {e}")
            return None
    
    def get_tempo_and_seconds_per_bar(self, pm):
        """
        Extract tempo and calculate seconds per bar.
        Assumes 4/4 time signature (common for most music)
        """
        tempos = pm.get_tempo_changes()
        if len(tempos[1]) > 0:
            tempo = tempos[1][0]  # Use first tempo (BPM)
        else:
            tempo = 120.0  # Default tempo if not specified
        
        seconds_per_beat = 60.0 / tempo
        seconds_per_bar = seconds_per_beat * 4  # 4 beats per bar in 4/4 time
        return tempo, seconds_per_bar
    
    def midi_to_piano_roll(self, midi_path, duration_bars=16):
        """
        Convert MIDI to piano roll with normalized timing.
        
        Step 1: Convert MIDI to piano roll
        Step 2: Normalize timing resolution to steps_per_bar
        
        Args:
            midi_path: Path to MIDI file
            duration_bars: Number of bars to extract (default 16)
        
        Returns:
            piano_roll: numpy array of shape (time_steps, 88)
                        where time_steps = duration_bars * steps_per_bar
            success: Boolean indicating success
        """
        # Load the MIDI file
        pm = self.load_midi(midi_path)
        if pm is None:
            return None, False
        
        # Get tempo information
        tempo, seconds_per_bar = self.get_tempo_and_seconds_per_bar(pm)
        
        # Calculate total duration needed
        total_duration = duration_bars * seconds_per_bar
        
        # Create time points as numpy array (not list) - THIS FIXES THE ERROR
        time_points = np.array([0, total_duration])
        
        # Get raw piano roll at high FPS
        try:
            piano_roll_raw = pm.get_piano_roll(fs=self.fps, times=time_points)
        except Exception as e:
            warnings.warn(f"Failed to get piano roll: {e}")
            return None, False
        
        # If piano_roll_raw is empty or has wrong shape
        if piano_roll_raw.size == 0:
            return None, False
        
        # Trim to exact duration
        max_time_steps = int(total_duration * self.fps)
        if piano_roll_raw.shape[1] > max_time_steps:
            piano_roll_raw = piano_roll_raw[:, :max_time_steps]
        
        # Restrict to MIDI pitch range 21-108 (88 keys)
        full_piano_roll = np.zeros((NUM_PITCHES, piano_roll_raw.shape[1]))
        for pitch_idx in range(NUM_PITCHES):
            midi_note = MIDI_PITCH_MIN + pitch_idx
            if midi_note < piano_roll_raw.shape[0]:  # Check if note exists in range
                full_piano_roll[pitch_idx, :] = piano_roll_raw[midi_note, :]
        
        # Convert velocity to binary (note on/off)
        binary_piano_roll = (full_piano_roll > 0).astype(np.float32)
        
        # NORMALIZE TIMING RESOLUTION to steps_per_bar
        current_time_steps = binary_piano_roll.shape[1]
        target_time_steps = duration_bars * self.steps_per_bar
        
        # Downsample from current FPS to target steps
        indices = np.linspace(0, current_time_steps - 1, target_time_steps).astype(int)
        normalized_piano_roll = binary_piano_roll[:, indices]
        
        # Transpose to (time_steps, pitches) for easier modeling
        piano_roll_final = normalized_piano_roll.T
        
        return piano_roll_final, True
    
    def validate_midi(self, midi_path, min_bars=4):
        """
        Check if MIDI file is valid and long enough for processing.
        
        Args:
            midi_path: Path to MIDI file
            min_bars: Minimum number of bars required
        
        Returns:
            is_valid: Boolean
            message: String with reason
        """
        pm = self.load_midi(midi_path)
        if pm is None:
            return False, "Failed to load MIDI file"
        
        # Check duration
        duration = pm.get_end_time()
        if duration < min_bars * 2:  # Roughly 2 seconds per bar at 120 BPM
            return False, f"Too short: {duration:.2f} seconds"
        
        # Check if there are any notes
        total_notes = sum(len(instrument.notes) for instrument in pm.instruments)
        if total_notes < 10:
            return False, f"Too few notes: {total_notes}"
        
        return True, "Valid"