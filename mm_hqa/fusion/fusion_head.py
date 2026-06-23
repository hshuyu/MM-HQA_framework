"""
Fusion Head 

Multi-Layer Perceptron (MLP) that maps concatenated multi-modal features
to the final prediction score through 3-layer MLP. 
"""
import torch
import torch.nn as nn
from typing import List, Optional


class FusionHead(nn.Module):
    """
    Fusion Head 
    
    Multi-layer perceptron for mapping concatenated multi-modal features to final prediction score. 
    Structure: Linear -> LayerNorm -> ReLU -> Dropout -> ... -> Linear(1)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = None,
        dropout_rate: float = 0.2,
        output_dim: int = 1
    ):
        """
        Initialize fusion head 
        
        Args:
            input_dim: Input dimension 
            hidden_dims: List of hidden layer dimensions, default [512, 128] 
            dropout_rate: Dropout rate
            output_dim: Output dimension (default 1, regression task) 
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [512, 128]
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.output_dim = output_dim
        
        # Build MLP layers 
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = h_dim
        
        # Output layer 
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights 
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class GatedFusionHead(nn.Module):
    """
    Gated Fusion Head
    
    Learns a gating weight for each modality, dynamically adjusting the contribution of each modality.
    """
    
    def __init__(
        self,
        modality_dims: List[int],
        hidden_dim: int = 128,
        dropout_rate: float = 0.2,
        output_dim: int = 1
    ):
        """
        Initialize gated fusion head 
        
        Args:
            modality_dims: List of modality dimensions 
            hidden_dim: Hidden layer dimension 
            dropout_rate: Dropout rate 
            output_dim: Output dimension 
        """
        super().__init__()
        
        self.num_modalities = len(modality_dims)
        self.modality_dims = modality_dims
        
        # Gate network 
        total_dim = sum(modality_dims)
        self.gate_network = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, self.num_modalities),
            nn.Softmax(dim=-1)
        )
        
        # Projection layers for each modality
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            )
            for dim in modality_dims
        ])
        
        # Final prediction head 
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, modality_features: List[torch.Tensor]) -> torch.Tensor:

        # Concatenate all modalities for gating 
        concat_features = torch.cat(modality_features, dim=-1)
        
        # Compute gate weights 
        gates = self.gate_network(concat_features)  # (batch_size, num_modalities)
        
        # Project each modality 
        projected = []
        for i, feat in enumerate(modality_features):
            proj = self.projections[i](feat)
            projected.append(proj)
        
        # Gated weighted fusion 
        fused = torch.zeros_like(projected[0])
        for i in range(self.num_modalities):
            fused += gates[:, i:i+1] * projected[i]
        
        # Final prediction 
        output = self.predictor(fused)
        
        return output.squeeze(-1)
