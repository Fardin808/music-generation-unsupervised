# src/models/vae.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMEncoderVAE(nn.Module):
    """LSTM Encoder for VAE - outputs mean and log variance"""
    
    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers=2, dropout=0.2):
        super(LSTMEncoderVAE, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        batch_size = x.size(0)
        lstm_out, (hidden, cell) = self.lstm(x)
        
        hidden_last = hidden[-2:, :, :]
        hidden_combined = hidden_last.permute(1, 0, 2).contiguous().view(batch_size, -1)
        hidden_combined = self.dropout(hidden_combined)
        
        mu = self.fc_mu(hidden_combined)
        logvar = self.fc_logvar(hidden_combined)
        
        return mu, logvar


class LSTMDecoderVAE(nn.Module):
    """LSTM Decoder for VAE"""
    
    def __init__(self, latent_dim, hidden_dim, output_dim, seq_len, num_layers=2, dropout=0.2):
        super(LSTMDecoderVAE, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        
        self.fc_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.fc_cell = nn.Linear(latent_dim, hidden_dim * num_layers)
        
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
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


class GenreConditionedDecoder(nn.Module):
    """Genre-conditioned decoder for multi-genre generation"""
    
    def __init__(self, latent_dim, genre_dim, hidden_dim, output_dim, seq_len, num_layers=2, dropout=0.2):
        super(GenreConditionedDecoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        
        combined_dim = latent_dim + genre_dim
        
        self.fc_hidden = nn.Linear(combined_dim, hidden_dim * num_layers)
        self.fc_cell = nn.Linear(combined_dim, hidden_dim * num_layers)
        
        self.lstm = nn.LSTM(
            input_size=combined_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, z, genre_embedding):
        batch_size = z.size(0)
        combined = torch.cat([z, genre_embedding], dim=1)
        
        h0 = self.fc_hidden(combined).view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        c0 = self.fc_cell(combined).view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        
        combined_repeated = combined.unsqueeze(1).repeat(1, self.seq_len, 1)
        lstm_out, _ = self.lstm(combined_repeated, (h0, c0))
        x_recon = torch.sigmoid(self.fc_out(lstm_out))
        
        return x_recon


class VAE(nn.Module):
    """Complete Variational Autoencoder for Music Generation"""
    
    def __init__(self, input_dim=88, hidden_dim=256, latent_dim=64, seq_len=256, 
                 num_layers=2, dropout=0.2, num_genres=5, use_genre_conditioning=True):
        super(VAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.use_genre_conditioning = use_genre_conditioning
        
        self.encoder = LSTMEncoderVAE(input_dim, hidden_dim, latent_dim, num_layers, dropout)
        
        if use_genre_conditioning:
            self.genre_embedding = nn.Embedding(num_genres, latent_dim // 2)
            self.decoder = GenreConditionedDecoder(
                latent_dim, latent_dim // 2, hidden_dim, input_dim, seq_len, num_layers, dropout
            )
        else:
            self.decoder = LSTMDecoderVAE(latent_dim, hidden_dim, input_dim, seq_len, num_layers, dropout)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, genre_ids=None):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        
        if self.use_genre_conditioning and genre_ids is not None:
            genre_emb = self.genre_embedding(genre_ids)
            x_recon = self.decoder(z, genre_emb)
        else:
            x_recon = self.decoder(z)
        
        return x_recon, mu, logvar, z
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z, genre_ids=None):
        if self.use_genre_conditioning and genre_ids is not None:
            genre_emb = self.genre_embedding(genre_ids)
            return self.decoder(z, genre_emb)
        else:
            return self.decoder(z)
    
    def generate(self, num_samples, genre_ids=None, device='cuda', temperature=0.8):
        z = torch.randn(num_samples, self.latent_dim, device=device)
        
        if self.use_genre_conditioning:
            if genre_ids is None:
                genre_ids = torch.randint(0, 5, (num_samples,), device=device)
            genre_emb = self.genre_embedding(genre_ids)
            generated = self.decoder(z, genre_emb)
        else:
            generated = self.decoder(z)
        
        generated = generated / temperature
        generated = (generated > 0.5).float()
        
        return generated, genre_ids

# Add this at the end of vae.py
class PureVAE(nn.Module):
    """Pure VAE - No genre conditioning"""
    
    def __init__(self, input_dim=88, hidden_dim=256, latent_dim=32, seq_len=256, 
                 num_layers=2, dropout=0.2):
        super(PureVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        
        self.encoder = LSTMEncoderVAE(input_dim, hidden_dim, latent_dim, num_layers, dropout)
        self.decoder = LSTMDecoderVAE(latent_dim, hidden_dim, input_dim, seq_len, num_layers, dropout)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar, z
    
    def generate(self, num_samples, device='cuda', temperature=0.8):
        z = torch.randn(num_samples, self.latent_dim, device=device)
        generated = self.decoder(z)
        generated = generated / temperature
        generated = (generated > 0.5).float()
        return generated