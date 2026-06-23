"""
Cross-Modal Attention 

Performs attention interaction between text and visual modalities,
allowing text features to attend to visual information and enhance multi-modal fusion. 
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossModalAttention(nn.Module):
    """
    Cross-Modal Attention 
    
    Performs attention interaction between two modalities, with Q from one modality and K/V from another.
    Default configuration: Q from text, K/V from vis. 
    """
    
    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        """
        Initialize cross-modal attention 
        
        Args:
            dim: Feature dimension 
            num_heads: Number of attention heads 
            dropout: Dropout rate 
        """
        super().__init__()
        
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Q, K, V projections 
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        
        # Output projection 
        self.out_proj = nn.Linear(dim, dim)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        
        # LayerNorm
        self.norm = nn.LayerNorm(dim)
    
    def forward(
        self,
        h_query: torch.Tensor,
        h_key_value: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass 
        
        Args:
            h_query: Query modality features 
            h_key_value: Key/Value modality features 
            return_attention: Whether to return attention weights 
        
        Returns:
            Fused features 
            If return_attention=True, also returns attention weights 
        """
        B = h_query.size(0)
        
        # Projection 
        Q = self.q_proj(h_query)  # (B, dim)
        K = self.k_proj(h_key_value)  # (B, dim)
        V = self.v_proj(h_key_value)  # (B, dim)
        
        # Reshape to multi-head form
        Q = Q.view(B, self.num_heads, self.head_dim)
        K = K.view(B, self.num_heads, self.head_dim)
        V = V.view(B, self.num_heads, self.head_dim)
        
        # Compute attention scores 
        # Since both are single token, attention scores are (B, num_heads, 1, 1)
        # Transpose batch and head dimensions 
        Q = Q.transpose(0, 1)  # (num_heads, B, head_dim)
        K = K.transpose(0, 1)
        V = V.transpose(0, 1)
        
        # Compute attention 
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (num_heads, B, B)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention 
        out = torch.matmul(attn, V)  # (num_heads, B, head_dim)
        
        # Convert back to original shape
        out = out.transpose(0, 1).contiguous()  # (B, num_heads, head_dim)
        out = out.view(B, self.dim)  # (B, dim)
        
        # Output projection and residual connection 
        out = self.out_proj(out)
        out = self.out_dropout(out)
        
        # Residual connection + LayerNorm 
        out = self.norm(out + h_query)
        
        if return_attention:
            return out, attn
        
        return out


class CrossModalAttentionMultiToken(nn.Module):
    """
    Multi-Token Cross-Modal Attention 
    
    Suitable for cases where input is a sequence (multiple tokens). 
    E.g., text has multiple paragraphs, vis has multiple image features. 
    """
    
    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        """
        Initialize multi-token cross-modal attention 
        
        Args:
            dim: Feature dimension 
            num_heads: Number of attention heads 
            dropout: Dropout rate 
        """
        super().__init__()
        
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
    
    def forward(
        self,
        h_query: torch.Tensor,
        h_key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            h_query: Query modality features 
            h_key_value: Key/Value modality features 
            key_padding_mask: Key padding mask 
        
        Returns:
            Fused features 
        """
        B, L_q, _ = h_query.shape
        L_kv = h_key_value.shape[1]
        
        # Projection 
        Q = self.q_proj(h_query)  # (B, L_q, dim)
        K = self.k_proj(h_key_value)  # (B, L_kv, dim)
        V = self.v_proj(h_key_value)  # (B, L_kv, dim)
        
        # Multi-head reshape 
        Q = Q.view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, L_q, head_dim)
        K = K.view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores 
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, num_heads, L_q, L_kv)
        
        # Padding mask
        if key_padding_mask is not None:
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention 
        out = torch.matmul(attn, V)  # (B, num_heads, L_q, head_dim)
        
        # Convert back 
        out = out.transpose(1, 2).contiguous().view(B, L_q, self.dim)
        
        out = self.out_proj(out)
        out = self.out_dropout(out)
        out = self.norm(out + h_query)
        
        return out
