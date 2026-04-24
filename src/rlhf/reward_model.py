# src/rlhf/reward_model.py
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

class RewardModel(nn.Module):
    """
    Neural network that predicts human preference scores (1-5)
    Input: Piano roll (batch, time, pitches)
    Output: Score (1-5)
    """
    
    def __init__(self, input_dim=88, hidden_dim=128):
        super(RewardModel, self).__init__()
        
        # Input: (batch, time, pitches) -> permute to (batch, pitches, time)
        # Conv1d expects (batch, channels, time)
        
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # x shape: (batch, time, pitches) -> (batch, pitches, time)
        x = x.permute(0, 2, 1)
        
        # Now x shape: (batch, 88, time)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        
        # Global pooling: (batch, 256, time) -> (batch, 256)
        x = self.global_pool(x).squeeze(-1)
        
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        reward = torch.sigmoid(self.fc3(x)) * 4 + 1  # Scale to 1-5
        
        return reward


class HumanPreferenceReward:
    """
    Wrapper that provides reward scores
    """
    
    def __init__(self, model_path=None):
        self.use_model = False
        
        if model_path and Path(model_path).exists():
            self.model = RewardModel()
            self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
            self.model.eval()
            self.use_model = True
            print("✓ Loaded trained reward model")
        else:
            print("⚠️ Using heuristic reward (no trained model)")
    
    def get_reward(self, piano_roll, human_rating=None):
        """Get reward score (1-5)"""
        if human_rating is not None:
            return human_rating
        
        elif self.use_model:
            with torch.no_grad():
                if len(piano_roll.shape) == 2:
                    x = torch.FloatTensor(piano_roll).unsqueeze(0)
                else:
                    x = torch.FloatTensor(piano_roll)
                reward = self.model(x).item()
            return reward
        
        else:
            # Heuristic: note density
            note_density = np.mean(piano_roll)
            reward = 1 + note_density * 4
            return min(5, max(1, reward))
    
    def train_reward_model(self, training_data):
        """Train reward model on human ratings"""
        self.model = RewardModel()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        print("\n📊 Training Reward Model...")
        
        for epoch in range(100):
            total_loss = 0
            for piano_roll, rating in training_data:
                x = torch.FloatTensor(piano_roll).unsqueeze(0)
                target = torch.FloatTensor([rating])
                
                optimizer.zero_grad()
                output = self.model(x)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if epoch % 20 == 0:
                print(f"  Epoch {epoch}: Loss = {total_loss/len(training_data):.4f}")
        
        torch.save(self.model.state_dict(), 'models/checkpoints/reward_model.pth')
        print("✓ Reward model saved!")
        self.use_model = True