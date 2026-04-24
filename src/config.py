# src/config.py
import os
from pathlib import Path

# Try to import torch for GPU detection
try:
    import torch
    USE_GPU = torch.cuda.is_available()
except ImportError:
    USE_GPU = False

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_MIDI_DIR = DATA_DIR / "raw-midi"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_TEST_SPLIT_DIR = PROCESSED_DIR / "train_test_split"

# LMD-matched paths
LMD_MATCHED_DIR = RAW_MIDI_DIR / "lmd_matched"
LMD_METADATA_DIR = RAW_MIDI_DIR / "lmd_matched_metadata"  # For genre extraction

# Preprocessing parameters
STEPS_PER_BAR = 16
DEFAULT_BARS = 16
WINDOW_SIZE = STEPS_PER_BAR * DEFAULT_BARS
STRIDE = WINDOW_SIZE // 2

# Music parameters
MIDI_PITCH_MIN = 21
MIDI_PITCH_MAX = 108
NUM_PITCHES = MIDI_PITCH_MAX - MIDI_PITCH_MIN + 1

# Genres
TARGET_GENRES = ['classical', 'jazz', 'rock', 'pop', 'electronic']

# Train/validation/test split
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 2026

# Full dataset settings
MAX_TRAINING_WINDOWS = None      # None = use ALL available windows
MAX_FILES_PER_GENRE = 5000       # For balanced dataset

# Training hyperparameters
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 0.001

# KL Annealing for VAE
KL_ANNEALING_EPOCHS = 20
KL_BETA_MAX = 1.0

# Early stopping
EARLY_STOPPING_PATIENCE = 10

# Model saving
SAVE_BEST_ONLY = True
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"