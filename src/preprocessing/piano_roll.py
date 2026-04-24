# src/preprocessing/piano_roll.py
import numpy as np
from pathlib import Path


class PianoRollProcessor:
    """
    Segments piano rolls into fixed-length windows.
    Satisfies PDF requirement: Segment sequences into fixed-length windows
    """
    
    def __init__(self, window_size=256, stride=128):
        """
        Args:
            window_size: Fixed length of each window in time steps (PDF requirement)
            stride: Overlap between consecutive windows
        """
        self.window_size = window_size
        self.stride = stride
    
    def segment_into_windows(self, piano_roll):
        """
        Split a piano roll into overlapping fixed-length windows.
        
        Args:
            piano_roll: numpy array of shape (time_steps, 88)
        
        Returns:
            windows: List of numpy arrays, each shape (window_size, 88)
        """
        # Skip if piano roll is shorter than window
        if piano_roll.shape[0] < self.window_size:
            return []
        
        windows = []
        for start in range(0, piano_roll.shape[0] - self.window_size + 1, self.stride):
            window = piano_roll[start:start + self.window_size]
            windows.append(window)
        
        return windows
    
    def save_window(self, window, output_path):
        """Save a single window as a .npy file"""
        np.save(output_path, window)
    
    def load_window(self, file_path):
        """Load a window from a .npy file"""
        return np.load(file_path)
    
    def get_window_info(self, window):
        """Get information about a window for debugging"""
        return {
            'shape': window.shape,
            'dtype': str(window.dtype),
            'min_value': float(window.min()),
            'max_value': float(window.max()),
            'density': float(window.mean())  # percentage of notes on
        }