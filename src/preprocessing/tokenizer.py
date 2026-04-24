# src/preprocessing/midi_event_tokenizer.py
import numpy as np
import pretty_midi
from pathlib import Path
import json
from collections import Counter

class MIDIEventTokenizer:
    """
    Dense tokenizer for MIDI events.
    Converts MIDI to sequence of note events (no time shifts).
    """
    
    def __init__(self):
        # Special tokens
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        
        # Note tokens: 88 pitches
        self.note_on_start = 3
        self.note_off_start = 3 + 88  # 91
        
        # Velocity tokens (8 levels)
        self.velocity_start = 3 + 176  # 179
        self.num_velocities = 8
        self.vocab_size = self.velocity_start + self.num_velocities  # 187
        
        print(f"Dense vocabulary size: {self.vocab_size}")
        print(f"  - NOTE_ON tokens: {self.note_on_start} to {self.note_off_start - 1}")
        print(f"  - NOTE_OFF tokens: {self.note_off_start} to {self.velocity_start - 1}")
        print(f"  - VELOCITY tokens: {self.velocity_start} to {self.vocab_size - 1}")
    
    def _get_velocity_token(self, velocity):
        """Convert velocity to token (8 levels)"""
        level = min(7, velocity // 16)
        return self.velocity_start + level
    
    def midi_to_events(self, midi_path, min_notes=10):
        """
        Convert MIDI file to dense event sequence.
        
        Returns:
            events: List of token IDs
            success: Boolean
        """
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            
            # Collect all notes from all instruments
            all_notes = []
            for instrument in pm.instruments:
                if not instrument.is_drum:
                    for note in instrument.notes:
                        all_notes.append(note)
            
            if len(all_notes) < min_notes:
                return None, False
            
            # Sort notes by start time
            all_notes.sort(key=lambda x: x.start)
            
            events = [self.bos_token_id]
            
            for note in all_notes:
                # Note ON event
                pitch = note.pitch - 21  # Convert to 0-87
                if 0 <= pitch < 88:
                    events.append(self.note_on_start + pitch)
                    
                    # Velocity event
                    velocity = min(127, max(0, note.velocity))
                    events.append(self._get_velocity_token(velocity))
                    
                    # Note OFF event
                    events.append(self.note_off_start + pitch)
            
            events.append(self.eos_token_id)
            
            # Limit sequence length
            if len(events) > 1024:
                events = events[:1024]
            
            return events, True
            
        except Exception as e:
            return None, False
    
    def events_to_midi(self, events, tempo=120, output_path=None):
        """
        Convert event sequence back to MIDI.
        """
        midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        piano = pretty_midi.Instrument(program=0, name='Piano')
        
        current_time = 0.0
        time_step = 0.1  # 100ms per event
        active_notes = {}
        
        i = 0
        while i < len(events):
            token = events[i]
            
            if token == self.bos_token_id or token == self.pad_token_id:
                i += 1
                continue
            if token == self.eos_token_id:
                break
            
            # NOTE_ON
            if self.note_on_start <= token < self.note_off_start:
                pitch = token - self.note_on_start + 21
                velocity = 80  # default
                
                # Look ahead for velocity token
                if i + 1 < len(events):
                    next_token = events[i + 1]
                    if self.velocity_start <= next_token < self.velocity_start + self.num_velocities:
                        velocity = (next_token - self.velocity_start) * 16
                        i += 1
                
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=current_time,
                    end=current_time + 0.5
                )
                piano.notes.append(note)
            
            current_time += time_step
            i += 1
        
        midi.instruments.append(piano)
        
        if output_path:
            midi.write(str(output_path))
        
        return midi
    
    def save(self, save_path):
        """Save tokenizer config"""
        with open(save_path, 'w') as f:
            json.dump({
                'vocab_size': self.vocab_size,
                'pad_token_id': self.pad_token_id,
                'bos_token_id': self.bos_token_id,
                'eos_token_id': self.eos_token_id,
                'note_on_start': self.note_on_start,
                'note_off_start': self.note_off_start,
                'velocity_start': self.velocity_start,
                'num_velocities': self.num_velocities
            }, f, indent=2)
        print(f"Tokenizer saved to {save_path}")
    
    def load(self, load_path):
        """Load tokenizer config"""
        with open(load_path, 'r') as f:
            data = json.load(f)
        self.vocab_size = data['vocab_size']
        self.pad_token_id = data['pad_token_id']
        self.bos_token_id = data['bos_token_id']
        self.eos_token_id = data['eos_token_id']
        self.note_on_start = data['note_on_start']
        self.note_off_start = data['note_off_start']
        self.velocity_start = data['velocity_start']
        self.num_velocities = data['num_velocities']
        return self


def create_dense_dataset(midi_dir, output_path, max_files=10000):
    """Create dense event dataset from MIDI files"""
    
    tokenizer = MIDIEventTokenizer()
    midi_files = list(Path(midi_dir).glob("**/*.mid"))[:max_files]
    
    all_events = []
    valid_count = 0
    
    for midi_path in midi_files:
        events, success = tokenizer.midi_to_events(midi_path)
        if success and events:
            all_events.append(events)
            valid_count += 1
    
    # Save dataset
    with open(output_path, 'w') as f:
        json.dump(all_events, f, indent=2)
    
    print(f"Created dataset with {valid_count} sequences")
    print(f"Average sequence length: {np.mean([len(e) for e in all_events]):.1f}")
    
    return all_events


if __name__ == "__main__":
    from config import LMD_MATCHED_DIR
    
    output_path = Path('data/processed/dense_events.json')
    create_dense_dataset(LMD_MATCHED_DIR, output_path, max_files=10000)