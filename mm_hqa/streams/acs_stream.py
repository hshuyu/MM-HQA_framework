"""
ACS: Academic Context Stream

Extracts academic background features from thesis metadata 

Input: Thesis metadata (word count, figures, tables, formulas, references, avg sentence length, institution, discipline)
Output: 512-dim feature vector 

Encoding methods:
- Numeric features: Sinusoidal positional encoding 
- Categorical features: Fixed random embedding 
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class ACSStream:
    """
    Academic Context Stream (ACS) 
    
    Encodes thesis metadata into fixed-dimensional feature vectors. 
    
    Contains 6 numeric features and 2 categorical features, each encoded as embed_dim dimensions. 
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize ACS Stream 
        
        Args:
            config: Configuration dictionary 
                - embed_dim: Encoding dimension per feature 
                - use_log_scale: Whether to apply log scale to word count 
                - numeric_features: List of numeric features
                - categorical_features: List of categorical features
        """
        if config is None:
            config = {}
        
        self.embed_dim = config.get('embed_dim', 64)
        self.use_log_scale = config.get('use_log_scale', True)
        self.numeric_features = config.get('numeric_features', [
            'WordCount', 'FigureCount', 'TableCount',
            'FormulaCount', 'ReferenceCount', 'AvgSentenceLength'
        ])
        self.categorical_features = config.get('categorical_features', [
            'Institution', 'Discipline'
        ])
        
        # Mapping tables (built at runtime)
        self.categorical_maps: Dict[str, Dict[str, int]] = {}
        self.numeric_ranges: Dict[str, Tuple[float, float]] = {}
        
        # Output dimension 
        self.output_dim = (len(self.numeric_features) + len(self.categorical_features)) * self.embed_dim
        logger.info(f"ACS Stream initialized, output dimension: {self.output_dim}")
    
    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit on dataset, build mappings and compute numeric ranges 
        
        Args:
            df: DataFrame with all feature columns 
        """
        # Build categorical feature mappings 
        for feat in self.categorical_features:
            if feat in df.columns:
                self.categorical_maps[feat] = self._build_mapping(df[feat])
                logger.info(f"  {feat}: {len(self.categorical_maps[feat])} categories")
        
        # Compute numeric feature ranges 
        for feat in self.numeric_features:
            if feat in df.columns:
                self.numeric_ranges[feat] = self._compute_range(df[feat])
        
        logger.info(f"ACS Stream fit complete, numeric features: {len(self.numeric_features)}, "
                   f"categorical features : {len(self.categorical_features)}")
    
    def _build_mapping(self, series: pd.Series) -> Dict[str, int]:
        """
        Build category-to-ID mapping
        
        Args:
            series: Series of categorical values
        
        Returns:
            Dictionary mapping category names to IDs 
        """
        unique_vals = series.dropna().unique()
        unique_vals = [v for v in unique_vals if v and str(v).strip()
                       and str(v).lower() not in ['nan', 'unknown', '']]
        return {val: idx for idx, val in enumerate(sorted(unique_vals))}
    
    def _compute_range(self, series: pd.Series) -> Tuple[float, float]:
        """
        Compute reasonable range for numeric features (1%-99% percentiles) 
        
        Args:
            series: Series of numeric values 
        
        Returns:
            Tuple of (min_value, max_value) 
        """
        min_v, max_v = series.quantile([0.01, 0.99])
        return (max(0, min_v), max(1, max_v))
    
    def _encode_numeric(self, value: float, feature_name: str) -> np.ndarray:
        """
        Sinusoidal positional encoding for numeric features 
        
        Args:
            value: Numeric value 
            feature_name: Feature name 
        
        Returns:
            embed_dim dimensional encoding vector 
        """
        min_val, max_val = self.numeric_ranges.get(feature_name, (0, 1))
        
        # Normalize to [0, 1] 
        if max_val > min_val:
            t = (value - min_val) / (max_val - min_val)
        else:
            t = 0.5
        t = np.clip(t, 0, 1)
        
        # Sinusoidal positional encoding 
        half_dim = self.embed_dim // 2
        freqs = np.exp(np.linspace(0, np.log(100), half_dim))
        angles = t * freqs * 2 * np.pi
        emb = np.concatenate([np.sin(angles), np.cos(angles)]).astype(np.float32)
        
        # L2 normalization 
        return emb / (np.linalg.norm(emb) + 1e-8)
    
    def _get_fixed_embedding(self, idx: int, offset: int = 0) -> np.ndarray:
        """
        Get fixed but deterministic random embedding 
        
        Args:
            idx: Category ID 
            offset: Random seed offset (avoids same embedding for different features) 
        
        Returns:
            embed_dim dimensional encoding vector 
        """
        np.random.seed(idx + offset)
        emb = np.random.randn(self.embed_dim).astype(np.float32)
        return emb / (np.linalg.norm(emb) + 1e-8)
    
    def encode_single(self, row: pd.Series) -> np.ndarray:
        """
        Encode metadata for a single thesis 
        
        Args:
            row: Series with all features 
        
        Returns:
            Encoded feature vector 
        """
        # Numeric feature encoding 
        numeric_embeddings = []
        for feat in self.numeric_features:
            val = row.get(feat, 0)
            
            # Log scale for word count 
            if feat == 'WordCount' and self.use_log_scale and val > 0:
                val = np.log(val)
            
            numeric_embeddings.append(self._encode_numeric(val, feat))
        
        # Categorical feature encoding 
        categorical_embeddings = []
        for i, feat in enumerate(self.categorical_features):
            feat_map = self.categorical_maps.get(feat, {})
            val = row.get(feat, '')
            idx = feat_map.get(val, len(feat_map))
            # Use offset to avoid same embedding for different features 
            emb = self._get_fixed_embedding(idx, offset=i * 10000)
            categorical_embeddings.append(emb)
        
        # Concatenate all features 
        all_embeddings = numeric_embeddings + categorical_embeddings
        h_meta = np.concatenate(all_embeddings).astype(np.float32)
        
        # L2 normalization 
        h_meta = h_meta / (np.linalg.norm(h_meta) + 1e-8)
        
        return h_meta
    
    def batch_encode(
        self,
        df: pd.DataFrame,
        output_dir: Optional[str] = None,
        id_column: str = 'MatchID'
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Batch encode thesis metadata 
        
        Args:
            df: DataFrame with all features 
            output_dir: Output directory, saves npy files per sample if provided 
            id_column: ID column name 
        
        Returns:
            (feature_matrix, id_list)
        """
        # Fit if not already fitted
        if not self.categorical_maps:
            self.fit(df)
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)
        
        features = []
        ids = []
        
        for idx, row in df.iterrows():
            h_meta = self.encode_single(row)
            features.append(h_meta)
            
            match_id = str(row.get(id_column, idx))
            ids.append(match_id)
            
            if output_dir:
                np.save(output_dir / f"{match_id}_hmeta.npy", h_meta)
            
            if (idx + 1) % 100 == 0:
                logger.info(f"Processed {idx + 1}/{len(df)}...")
        
        feature_matrix = np.stack(features)
        logger.info(f"Batch encoding complete, total{len(features)} theses, "
                   f"dimension: {feature_matrix.shape}")
        
        return feature_matrix, ids
    
    def get_output_dim(self) -> int:
    
        return self.output_dim
