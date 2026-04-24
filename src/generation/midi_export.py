# src/generation/midi_export.py
import numpy as np
import pretty_midi
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import MIDI_PITCH_MIN

class MIDIExporter:
    def __init__(self, steps_per_bar=16, tempo=120):
        self.steps_per_bar = steps_per_bar
        self.tempo = tempo
        self.seconds_per_step = (60.0 / tempo) * 4 / steps_per_bar
    
    def piano_roll_to_midi(self, piano_roll, output_path, velocity=100):
        midi = pretty_midi.PrettyMIDI(initial_tempo=self.tempo)
        piano = pretty_midi.Instrument(program=0, name='Piano')
        
        active_notes = {}
        
        for t in range(piano_roll.shape[0]):
            current_time = t * self.seconds_per_step
            current_notes = set(np.where(piano_roll[t] > 0.5)[0])
            
            # Turn off notes
            for note_idx in list(active_notes.keys()):
                if note_idx not in current_notes:
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=MIDI_PITCH_MIN + note_idx,
                        start=active_notes[note_idx],
                        end=current_time
                    )
                    piano.notes.append(note)
                    del active_notes[note_idx]
            
            # Turn on new notes
            for note_idx in current_notes:
                if note_idx not in active_notes:
                    active_notes[note_idx] = current_time
        
        # Turn off remaining notes
        end_time = piano_roll.shape[0] * self.seconds_per_step
        for note_idx, start_time in active_notes.items():
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=MIDI_PITCH_MIN + note_idx,
                start=start_time,
                end=end_time
            )
            piano.notes.append(note)
        
        midi.instruments.append(piano)
        midi.write(str(output_path))
    
    def batch_export(self, piano_rolls, output_dir, prefix="generated"):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        exported_files = []
        for i, piano_roll in enumerate(piano_rolls):
            output_path = output_dir / f"{prefix}_{i+1:03d}.mid"
            self.piano_roll_to_midi(piano_roll, output_path)
            exported_files.append(output_path)
        
        print(f"   Exported {len(exported_files)} MIDI files")
        return exported_files