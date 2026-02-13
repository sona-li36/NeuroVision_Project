import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        # PyTorch's optimized implementation of multi-head attention
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        # x shape: [Batch, Seq_Len, Embed_Dim]
        # Multi-head attention allows the model to attend to information from 
        # different representation subspaces.
        attn_output, _ = self.attn(x, x, x)
        return self.norm(x + attn_output) # Residual connection + Norm

class NeuroVisionHybrid(nn.Module):
    def __init__(self, input_channels, time_steps=440, embedding_dim=768):
        super(NeuroVisionHybrid, self).__init__()
        
        # 1. CNN FRONT-END: Spatial-Temporal Feature Extractor
        # Role: "The Eyes" - Extracts local patterns and reduces noise
        self.cnn_stem = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(100) # Reduces time steps to a fixed sequence length
        )
        
        # 2. TRANSFORMER BACK-END: Temporal Reasoning
        # Role: "The Brain" - Captures global context and long-range dependencies
        self.transformer_layer = MultiHeadAttention(embed_dim=128, num_heads=8)
        
        # 3. PROJECTION: Alignment with CLIP space
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 100, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, embedding_dim)
        )

    def forward(self, x):
        # x shape: [Batch, Channels, Time]
        
        # Step 1: CNN Feature Extraction
        x = self.cnn_stem(x) # Shape: [Batch, 128, 100]
        
        # Step 2: Prepare for Transformer (Batch, Seq, Dim)
        x = x.transpose(1, 2) # Shape: [Batch, 100, 128]
        
        # Step 3: Global Attention
        x = self.transformer_layer(x) # Shape: [Batch, 100, 128]
        
        # Step 4: Final Projection to 768-D
        embedding = self.projection(x) # Shape: [Batch, 768]
        
        # Normalize to live in the CLIP/Stable Diffusion latent space
        return F.normalize(embedding, p=2, dim=1)

# --- TEST THE HYBRID ---
if __name__ == "__main__":
    # Test with 128 channels (PerceiveLab)
    model = NeuroVisionHybrid(input_channels=128)
    dummy_eeg = torch.randn(4, 128, 440) # [Batch, Channels, Time]
    output = model(dummy_eeg)
    print(f"Hybrid Output Shape: {output.shape}") # Should be [4, 768]
    print("✅ Hybrid CNN-Transformer successfully built!")