# src/models/autoencoder.py
import torch
import torch.nn as nn

class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers=1, dropout=0.1):
        super(LSTMEncoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        batch_size = x.size(0)
        lstm_out, (hidden, cell) = self.lstm(x)
        hidden_last = hidden[-2:, :, :]
        hidden_combined = hidden_last.permute(1, 0, 2).contiguous().view(batch_size, -1)
        hidden_combined = self.dropout(hidden_combined)
        z = self.fc_mu(hidden_combined)
        return z

class LSTMDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim, seq_len, num_layers=1, dropout=0.1):
        super(LSTMDecoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        
        self.fc_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.fc_cell = nn.Linear(latent_dim, hidden_dim * num_layers)
        
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, z):
        batch_size = z.size(0)
        
        h0 = self.fc_hidden(z).view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        c0 = self.fc_cell(z).view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        
        z_repeated = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        lstm_out, _ = self.lstm(z_repeated, (h0, c0))
        x_recon = torch.sigmoid(self.fc_out(lstm_out))
        
        return x_recon

class LSTMEncoderDecoder(nn.Module):
    def __init__(self, input_dim=88, hidden_dim=128, latent_dim=32, seq_len=256, num_layers=1, dropout=0.1):
        super(LSTMEncoderDecoder, self).__init__()
        self.encoder = LSTMEncoder(input_dim, hidden_dim, latent_dim, num_layers, dropout)
        self.decoder = LSTMDecoder(latent_dim, hidden_dim, input_dim, seq_len, num_layers, dropout)
    
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def generate(self, num_samples, device='cpu', temperature=0.8):
        z = torch.randn(num_samples, 32, device=device)
        generated = self.decoder(z)
        generated = generated / temperature
        generated = (generated > 0.5).float()
        return generated