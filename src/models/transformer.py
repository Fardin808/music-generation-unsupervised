# src/models/transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class TransformerMusicGenerator(nn.Module):
    """Transformer-based music generator (decoder only)"""
    
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4, 
                 dim_feedforward=1024, dropout=0.1, max_seq_len=512):
        super(TransformerMusicGenerator, self).__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        # Output projection
        self.output_layer = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, mask=None):
        """
        Forward pass for training
        
        Args:
            x: Input tokens (batch_size, seq_len)
            mask: Attention mask (optional)
        
        Returns:
            logits: Output logits (batch_size, seq_len, vocab_size)
        """
        # Embed tokens
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Create causal mask (prevent looking at future tokens)
        if mask is None:
            mask = self.generate_causal_mask(x.size(1)).to(x.device)
        
        # Transformer decoder (self-attention only for autoregressive)
        output = self.transformer_decoder(x, x, tgt_mask=mask)
        
        # Project to vocabulary
        logits = self.output_layer(output)
        
        return logits
    
    def generate_causal_mask(self, size):
        """Create causal mask for autoregressive generation"""
        mask = torch.triu(torch.ones(size, size) * float('-inf'), diagonal=1)
        return mask
    
    def generate(self, start_token, max_length=512, temperature=1.0, device='cuda'):
        """
        Generate music autoregressively
        
        Args:
            start_token: Starting token (BOS token ID)
            max_length: Maximum sequence length
            temperature: Sampling temperature (higher = more random)
            device: Device to run generation on
        
        Returns:
            generated_tokens: List of generated token IDs
        """
        self.eval()
        
        # Start with BOS token
        generated = torch.tensor([[start_token]], device=device)
        
        with torch.no_grad():
            for _ in range(max_length - 1):
                # Get predictions
                logits = self.forward(generated)
                
                # Get last token logits
                next_token_logits = logits[0, -1, :] / temperature
                
                # Apply softmax
                probs = F.softmax(next_token_logits, dim=-1)
                
                # Sample next token
                next_token = torch.multinomial(probs, 1)
                
                # Append to sequence
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
                
                # Stop if EOS token generated
                if next_token.item() == 2:  # EOS token ID
                    break
        
        return generated[0].tolist()
    
    def compute_perplexity(self, data_loader, device='cuda'):
        """
        Compute perplexity on validation set
        
        Perplexity = exp(1/T * Σ log p(x_t | x_{<t}))
        """
        self.eval()
        total_loss = 0
        total_tokens = 0
        
        criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore PAD token
        
        with torch.no_grad():
            for batch in data_loader:
                x = batch.to(device)
                
                # Shift input for autoregressive training
                input_ids = x[:, :-1]
                target_ids = x[:, 1:]
                
                logits = self.forward(input_ids)
                
                loss = criterion(logits.reshape(-1, self.vocab_size), target_ids.reshape(-1))
                
                total_loss += loss.item() * target_ids.numel()
                total_tokens += target_ids.numel()
        
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        
        return perplexity, avg_loss