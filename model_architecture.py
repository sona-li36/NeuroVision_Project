import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialEncoder(nn.Module):
    """Focuses on the 128-channel spatial relationships."""
    def __init__(self, input_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=1, stride=1), # Pointwise spatial filter
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Conv1d(64, 32, kernel_size=31, stride=2, padding=15),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Dropout(0.5) # Heavy dropout to stop overfitting
        )

    def forward(self, x):
        return self.conv(x)

class TemporalEncoder(nn.Module):
    """Focuses on the timing of the brainwaves using Attention."""
    def __init__(self, input_dim):
        super().__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=4, dim_feedforward=128, dropout=0.5, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

    def forward(self, x):
        return self.transformer(x)

class NeuroVisionDualStream(nn.Module):
    """The Dual-Model Fusion architecture."""
    def __init__(self, input_channels=128, embedding_dim=768):
        super().__init__()
        
        # Branch 1: Spatial
        self.spatial_stream = SpatialEncoder(input_channels)
        
        # Branch 2: Temporal
        self.temporal_stream = TemporalEncoder(input_dim=32)
        
        # Fusion & Bottleneck
        # Merges the two models into one 768-D CLIP vector
        # Fusion & Bottleneck
        # Merges the two models into one 768-D CLIP vector
        self.fusion_head = nn.Sequential(
            nn.Linear(32 * 246, 32), 
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.7), # Maximum regularization to break the 100% accuracy plateau
            nn.Linear(32, embedding_dim)
        )

    def forward(self, x):
        # x shape: [Batch, 128, 492]
        
        # 1. Process Spatial Stream
        feat_spatial = self.spatial_stream(x) # [Batch, 32, 246]
        
        # 2. Process Temporal Stream (on the spatial features)
        # Transpose for Transformer: [Batch, Seq, Dim]
        feat_temporal = feat_spatial.transpose(1, 2) 
        feat_fused = self.temporal_stream(feat_temporal)
        
        # 3. Final Fusion
        feat_fused = feat_fused.transpose(1, 2).flatten(1)
        embedding = self.fusion_head(feat_fused)
        
        return F.normalize(embedding, p=2, dim=1)