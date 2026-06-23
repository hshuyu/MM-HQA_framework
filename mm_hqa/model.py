"""
MM-HQA Model 

Multi-Modal Human-like Thesis Quality Assessment Model 
"""
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import logging

from .fusion.cross_modal_attention import CrossModalAttention
from .fusion.fusion_head import FusionHead

logger = logging.getLogger(__name__)


class MMHQAModel(nn.Module):
    """
    MM-HQA: Multi-Modal Human-like Thesis Quality Assessment 
    
    Integrates four modality streams：
    - HSS (Hierarchical Semantic Stream): Text semantics
    - VPAS (Visual Perception & Alignment Stream): Visual perception
    - LRES (Logic Reasoning Enhancement Stream): Logical reasoning
    - ACS (Academic Context Stream): Academic background
    
    Performs multi-modal fusion through Cross-Modal Attention and MLP fusion head. 
    """
    
    def __init__(self, config: Dict):
        """
        Initialize MM-HQA model
        
        Args:
            config: Configuration dictionary：
                - modalities: Modality dimension config
                - fusion: Fusion module config
                - use_cross_attention: Whether to use cross-modal attention 
                - ablation: Ablation study config (enable/disable modalities) 
        """
        super().__init__()
        
        self.config = config
        
        # Modality dimensions
        self.text_dim = config.get('modalities', {}).get('text_dim', 768)
        self.vis_dim = config.get('modalities', {}).get('vis_dim', 768)
        self.logic_dim = config.get('modalities', {}).get('logic_dim', 32)
        self.meta_dim = config.get('modalities', {}).get('meta_dim', 512)
        
        # Ablation configuration
        ablation = config.get('ablation', {})
        self.use_text = ablation.get('use_text', True)
        self.use_vis = ablation.get('use_vis', True)
        self.use_logic = ablation.get('use_logic', True)
        self.use_meta = ablation.get('use_meta', True)
        
        # Cross-modal attention 
        self.use_cross_attention = config.get('fusion', {}).get('use_cross_attention', True)
        
        if self.use_cross_attention and self.use_text and self.use_vis:
            # Ensure text and vis have same dimension 
            assert self.text_dim == self.vis_dim, \
                f"text_dim({self.text_dim}) must equal vis_dim({self.vis_dim}) for Cross-Attention / " 
            
            cross_attn_config = config.get('fusion', {}).get('cross_attention', {})
            self.cross_attention = CrossModalAttention(
                dim=self.text_dim,
                num_heads=cross_attn_config.get('num_heads', 8),
                dropout=cross_attn_config.get('dropout', 0.1)
            )
            logger.info("Cross-Modal Attention enabled (text ↔ vis) Cross-Modal Attention (text ↔ vis)")
        else:
            self.cross_attention = None
            logger.info("Cross-Modal Attention disabled Cross-Modal Attention")
        
        # Compute fusion input dimension 
        fusion_input_dim = self._compute_fusion_input_dim()
        logger.info(f"Fusion layer input dimension : {fusion_input_dim}")
        
        # Fusion head 
        fusion_config = config.get('fusion', {}).get('head', {})
        self.fusion_head = FusionHead(
            input_dim=fusion_input_dim,
            hidden_dims=fusion_config.get('hidden_dims', [512, 128]),
            dropout_rate=fusion_config.get('dropout', 0.2),
            output_dim=1
        )
        
        # Feature scaling (optional) 
        self.feature_scale = config.get('training', {}).get('feature_scale', 1.0)
        
        logger.info(f"MM-HQA model initialized, enabled modalities : "
                   f"text={self.use_text}, vis={self.use_vis}, "
                   f"logic={self.use_logic}, meta={self.use_meta}")
    
    def _compute_fusion_input_dim(self) -> int:
        """
        Compute fusion layer input dimension 
        
        Returns:
            int: Total dimension of fused features 
        """
        dim = 0
        
        if self.use_cross_attention and self.use_text and self.use_vis:
            # text and vis fused together count as one dimension 
            dim += self.text_dim
        else:
            if self.use_text:
                dim += self.text_dim
            if self.use_vis:
                dim += self.vis_dim
        
        if self.use_logic:
            dim += self.logic_dim
        if self.use_meta:
            dim += self.meta_dim
        
        return dim
    
    def forward(
        self,
        h_text: Optional[torch.Tensor] = None,
        h_vis: Optional[torch.Tensor] = None,
        h_logic: Optional[torch.Tensor] = None,
        h_meta: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        features_to_concat = []
        
        # Process cross-modal attention for text and vis 
        if self.use_cross_attention and self.cross_attention is not None:
            if h_text is not None and h_vis is not None:
                # Cross-modal attention fusion 
                h_text_vis = self.cross_attention(h_text, h_vis)
                features_to_concat.append(h_text_vis)
            elif h_text is not None:
                features_to_concat.append(h_text)
            elif h_vis is not None:
                features_to_concat.append(h_vis)
        else:
            # Direct concatenation 
            if self.use_text and h_text is not None:
                features_to_concat.append(h_text)
            if self.use_vis and h_vis is not None:
                features_to_concat.append(h_vis)
        
        # Concatenate other modalities 
        if self.use_logic and h_logic is not None:
            features_to_concat.append(h_logic * self.feature_scale)
        if self.use_meta and h_meta is not None:
            features_to_concat.append(h_meta)
        
        # Concatenate all features 
        if len(features_to_concat) == 0:
            raise ValueError("At least one modality must be enabled")
        
        fused_features = torch.cat(features_to_concat, dim=-1)
        
        # Fusion head prediction 
        output = self.fusion_head(fused_features)
        
        return output
    
    def get_enabled_modalities(self) -> List[str]:
        """
        Get list of enabled modalities 
        
        Returns:
            List of enabled modality names 
        """
        modalities = []
        if self.use_text:
            modalities.append('text')
        if self.use_vis:
            modalities.append('vis')
        if self.use_logic:
            modalities.append('logic')
        if self.use_meta:
            modalities.append('meta')
        return modalities
    
    def count_parameters(self) -> int:
        """
        Count number of trainable parameters 
        
        Returns:
            Total number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
