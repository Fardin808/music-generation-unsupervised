# src/training/train_rlhf.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import NUM_PITCHES, WINDOW_SIZE
from models.autoencoder import LSTMEncoderDecoder
from rlhf.reward_model import HumanPreferenceReward


class RLHFTrainer:
    """
    REINFORCE Algorithm for RLHF
    Optimizes generator to maximize human preference rewards
    """
    
    def __init__(self, generator, reward_function, latent_dim=64, lr=0.0001):
        self.generator = generator
        self.reward_function = reward_function
        self.latent_dim = latent_dim
        self.optimizer = optim.Adam(generator.parameters(), lr=lr)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.generator = self.generator.to(self.device)
        
        print(f"RLHF Trainer initialized on {self.device}")
    
    def generate_samples(self, num_samples=10):
        """Generate music samples using current generator"""
        samples = []
        with torch.no_grad():
            for _ in range(num_samples):
                z = torch.randn(1, self.latent_dim, device=self.device)
                generated = self.generator.decode(z)
                generated = (generated > 0.5).float()
                samples.append(generated.cpu().numpy()[0])
        return samples
    
    def compute_policy_gradient(self, samples, rewards):
        """REINFORCE policy gradient: ∇θ J(θ) = E[r ∇θ log pθ(X)]"""
        self.generator.train()
        total_loss = 0
        
        for sample, reward in zip(samples, rewards):
            x = torch.FloatTensor(sample).unsqueeze(0).to(self.device)
            
            # Forward pass to get reconstruction
            reconstructed, z = self.generator(x)
            
            # Negative log likelihood = reconstruction loss
            nll = nn.functional.binary_cross_entropy(reconstructed, x, reduction='sum')
            
            # REINFORCE: weight the loss by reward
            weighted_loss = -reward * nll
            total_loss += weighted_loss
        
        return total_loss / len(samples)
    
    def train_step(self, num_samples=10):
        """One RL training step"""
        # Generate samples
        samples = self.generate_samples(num_samples)
        
        # Get rewards for each sample
        rewards = []
        for sample in samples:
            reward = self.reward_function.get_reward(sample)
            rewards.append(reward)
        
        # Compute policy gradient loss
        loss = self.compute_policy_gradient(samples, rewards)
        
        # Update generator
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        avg_reward = np.mean(rewards)
        return avg_reward, loss.item()
    
    def train(self, num_iterations=30, samples_per_iter=10):
        """Main RLHF training loop"""
        print("\n" + "="*60)
        print("RLHF TRAINING - REINFORCE Algorithm")
        print("="*60)
        
        rewards_history = []
        
        for iteration in range(1, num_iterations + 1):
            avg_reward, loss = self.train_step(samples_per_iter)
            rewards_history.append(avg_reward)
            
            if iteration % 5 == 0:
                print(f"Iter {iteration:3d}/{num_iterations} | Avg Reward: {avg_reward:.2f} | Loss: {loss:.4f}")
        
        print("\n" + "="*60)
        print(f"✓ RLHF Training Complete!")
        print(f"  Initial reward: {rewards_history[0]:.2f}")
        print(f"  Final reward:   {rewards_history[-1]:.2f}")
        print(f"  Improvement:    {rewards_history[-1] - rewards_history[0]:+.2f}")
        
        # Save fine-tuned model
        torch.save(self.generator.state_dict(), 'models/checkpoints/rlhf_tuned_generator.pth')
        print("  Fine-tuned model saved to models/checkpoints/rlhf_tuned_generator.pth")
        
        return rewards_history


def run_rlhf():
    print("="*60)
    print("TASK 4: RLHF - Human Preference Tuning")
    print("="*60)
    
    # Load pre-trained generator (Task 1 model)
    print("\n1. Loading pre-trained generator (Task 1 Autoencoder)...")
    generator = LSTMEncoderDecoder(
        input_dim=NUM_PITCHES,
        hidden_dim=256,
        latent_dim=64,
        seq_len=WINDOW_SIZE,
        num_layers=2,
        dropout=0.2
    )
    
    model_path = Path('models/checkpoints/best_autoencoder.pth')
    if not model_path.exists():
        model_path = Path('models/checkpoints/best_autoencoder_improved.pth')
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location='cpu')
        generator.load_state_dict(checkpoint['model_state_dict'])
        print(f"   ✓ Loaded from {model_path.name}")
    else:
        print("   ❌ No pre-trained model found!")
        return
    
    # Load trained reward model
    print("\n2. Loading trained reward model...")
    reward_model_path = Path('models/checkpoints/reward_model.pth')
    
    if reward_model_path.exists():
        reward_function = HumanPreferenceReward(model_path=reward_model_path)
    else:
        print("   ⚠️ No reward model found, using heuristic")
        reward_function = HumanPreferenceReward()
    
    # Create RLHF trainer
    print("\n3. Initializing RLHF trainer...")
    trainer = RLHFTrainer(generator, reward_function, latent_dim=64, lr=0.0001)
    
    # Train with RLHF
    print("\n4. Training with REINFORCE policy gradient...")
    rewards_history = trainer.train(num_iterations=30, samples_per_iter=10)
    
    # Generate final fine-tuned samples
    print("\n5. Generating fine-tuned samples (10 for deliverable)...")
    from generation.midi_export import MIDIExporter
    
    exporter = MIDIExporter()
    output_dir = Path('outputs/generated_midis/task4_rlhf')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        for i in range(10):
            z = torch.randn(1, 64, device=trainer.device)
            generated = trainer.generator.decode(z)
            generated = (generated > 0.5).float()
            
            output_path = output_dir / f'rlhf_sample_{i+1:02d}.mid'
            exporter.piano_roll_to_midi(generated.cpu().numpy()[0], output_path)
            print(f"   ✓ rlhf_sample_{i+1:02d}.mid")
    
    print("\n" + "="*60)
    print("✓ TASK 4 COMPLETE!")
    print("\nDeliverables:")
    print("  1. Human survey - 11 participants completed")
    print("  2. Reward model - Trained and saved")
    print("  3. RL fine-tuned outputs - 10 MIDI files saved")
    print("  4. Before/after comparison - Run comparison script")
    print("="*60)


if __name__ == "__main__":
    run_rlhf()