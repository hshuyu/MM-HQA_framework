"""
VPAS: Visual Perception & Alignment Stream 

Extracts visual features from thesis figures 

Input / 输入: Thesis images + title/abstract/keywords 
Output / 输出: 768-dim feature vector

Processing pipeline:
1. Extract thesis images and corresponding captions 
2. Encode images with CLIP Image Encoder
3. Encode text descriptions with CLIP Text Encoder
4. Compute image-text similarity (cosine similarity)
5. Dual weight mechanism (α: image-caption match, β: image-topic relevance) 
6. Adaptive weighted aggregation 
7. MLP projection to output dimension 
"""
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class VPASStream:
    """
    Visual Perception & Alignment Stream (VPAS) 
    
    Extracts visual features from thesis figures, and captures the relevance between figures
    and thesis topics through image-text alignment mechanism. 
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize VPAS Stream 
        
        Args:
            config: Configuration dictionary：
                - clip_model: CLIP model name
                - alpha_weight: Image-caption match weight 
                - beta_weight: Image-topic relevance weight 
                - out_dim: Output dimension 
        """
        if config is None:
            config = {}
        
        self.clip_model_name = config.get('clip_model', 'openai/clip-vit-base-patch32')
        self.alpha_weight = config.get('alpha_weight', 0.6)
        self.beta_weight = config.get('beta_weight', 0.4)
        self.out_dim = config.get('out_dim', 768)
        
        # Models (lazy loading) 
        self._clip_processor = None
        self._clip_model = None
        
        # Output projection layer 
        self.projection = nn.Sequential(
            nn.Linear(512, self.out_dim),  # CLIP outputs 512 dim 
            nn.LayerNorm(self.out_dim),
            nn.ReLU()
        )
        
        # Output dimension
        self.output_dim = self.out_dim
        logger.info(f"VPAS Stream initialized, output dimension: {self.output_dim}")
    
    def _load_models(self):
        """
        Lazy load CLIP models
        """
        if self._clip_model is None:
            from transformers import CLIPProcessor, CLIPModel
            logger.info(f"Loading CLIP model: {self.clip_model_name}")
            self._clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self._clip_model = CLIPModel.from_pretrained(self.clip_model_name)
            self._clip_model.eval()
    
    def extract_figures_from_md(self, md_content: str, md_dir: str) -> List[Dict]:
        """
        Extract image information from Markdown file
        
        Args:
            md_content: Markdown content
            md_dir: Markdown file directory (for resolving relative paths)
        
        Returns:
            List of image information, each containing:
                - img_path: Image path
                - caption: Image caption 
                - context: Context text 
        """
        lines = md_content.split('\n')
        figures = []
        
        # Match Markdown image syntax: ![caption](path): ![caption](path)
        img_pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
        
        for i, line in enumerate(lines):
            matches = img_pattern.findall(line)
            for caption, img_path in matches:
                full_path = Path(md_dir) / img_path
                if full_path.exists():
                    # Extract context (surrounding lines) 
                    context_start = max(0, i - 2)
                    context_end = min(len(lines), i + 3)
                    context = ' '.join(lines[context_start:context_end])
                    
                    figures.append({
                        'img_path': str(full_path),
                        'caption': caption,
                        'context': context,
                        'line_num': i
                    })
        
        return figures
    
    def encode_image(self, img_path: str) -> np.ndarray:
        """
        Encode image with CLIP
        
        Args:
            img_path: Image path 
        
        Returns:
            Image feature vector 
        """
        self._load_models()
        
        try:
            image = Image.open(img_path).convert('RGB')
            inputs = self._clip_processor(images=image, return_tensors="pt")
            
            with torch.no_grad():
                image_features = self._clip_model.get_image_features(**inputs)
                image_features = F.normalize(image_features, p=2, dim=-1)
            
            return image_features.squeeze(0).numpy()
        except Exception as e:
            logger.warning(f"Failed to encode image {img_path}: {e}")
            return np.zeros(512, dtype=np.float32)
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text with CLIP 
        
        Args:
            text: Text content 
        
        Returns:
            Text feature vector 
        """
        self._load_models()
        
        try:
            inputs = self._clip_processor(text=text, return_tensors="pt", padding=True, truncation=True)
            
            with torch.no_grad():
                text_features = self._clip_model.get_text_features(**inputs)
                text_features = F.normalize(text_features, p=2, dim=-1)
            
            return text_features.squeeze(0).numpy()
        except Exception as e:
            logger.warning(f"Failed to encode text: {e}")
            return np.zeros(512, dtype=np.float32)
    
    def compute_alpha(self, img_feat: np.ndarray, caption: str) -> float:
        """
        Compute α weight: image-caption matching degree 
        
        Args:
            img_feat: Image feature 
            caption: Image caption
        
        Returns:
            α weight value
        """
        if not caption:
            return 0.5
        
        caption_feat = self.encode_text(caption)
        
        # Cosine similarity 
        similarity = np.dot(img_feat, caption_feat) / (
            np.linalg.norm(img_feat) * np.linalg.norm(caption_feat) + 1e-8
        )
        
        # Normalize to [0, 1] 
        alpha = (similarity + 1) / 2
        return float(alpha)
    
    def compute_beta(
        self,
        img_feat: np.ndarray,
        title: str,
        abstract: str,
        keywords: List[str]
    ) -> float:
        """
        Compute β weight: image-topic relevance 
        
        Args:
            img_feat: Image feature 
            title: Thesis title 
            abstract: Thesis abstract 
            keywords: List of keywords
        
        Returns:
            β weight value 
        """
        # Build topic texts 
        topic_texts = [title]
        if keywords:
            topic_texts.extend(keywords)
        if abstract:
            topic_texts.append(abstract[:200])  # Only use first 200 chars of abstract
        
        # Compute similarity between each topic text and image 
        similarities = []
        for text in topic_texts:
            if text:
                text_feat = self.encode_text(text)
                sim = np.dot(img_feat, text_feat) / (
                    np.linalg.norm(img_feat) * np.linalg.norm(text_feat) + 1e-8
                )
                similarities.append(sim)
        
        if not similarities:
            return 0.5
        
        # Take average similarity 
        avg_similarity = np.mean(similarities)
        
        # Normalize to [0, 1] 
        beta = (avg_similarity + 1) / 2
        return float(beta)
    
    def compute_combined_weight(
        self,
        alpha: float,
        beta: float
    ) -> float:
        """
        Compute combined weight 
        
        Args:
            alpha: Image-caption match degree 
            beta: Image-topic relevance 
        
        Returns:
            Combined weight 
        """
        return self.alpha_weight * alpha + self.beta_weight * beta
    
    def adaptive_aggregate(
        self,
        img_features: List[np.ndarray],
        weights: List[float]
    ) -> np.ndarray:
        """
        Adaptive weighted aggregation 
        
        Args:
            img_features: List of image features
            weights: List of weights 
        
        Returns:
            Aggregated feature vector 
        """
        if not img_features:
            return np.zeros(512, dtype=np.float32)
        
        features = np.stack(img_features)
        weights = np.array(weights, dtype=np.float32)
        
        # Weight normalization 
        weights = weights / (weights.sum() + 1e-8)
        
        # Weighted average 
        aggregated = np.sum(features * weights[:, np.newaxis], axis=0)
        
        return aggregated.astype(np.float32)
    
    def filter_outliers(self, features: List[Dict]) -> List[Dict]:
        """
        Filter outlier images (low quality or irrelevant) 
        
        Args:
            features: List of image features, each containing feature and weight 
        
        Returns:
            Filtered list 
        """
        if len(features) <= 2:
            return features
        
        # Sort by weight, remove bottom 20% 
        features_sorted = sorted(features, key=lambda x: x['weight'], reverse=True)
        keep_num = max(2, int(len(features) * 0.8))
        
        return features_sorted[:keep_num]
    
    def process_single(
        self,
        md_content: str,
        md_dir: str,
        title: str = "",
        abstract: str = "",
        keywords: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Process a single thesis, generate visual feature vector 
        
        Args:
            md_content: Thesis content in Markdown format 
            md_dir: Markdown file directory 
            title: Thesis title 
            abstract: Thesis abstract 
            keywords: List of keywords 
        
        Returns:
            768-dim feature vector 
        """
        if keywords is None:
            keywords = []
        
        # Extract images
        figures = self.extract_figures_from_md(md_content, md_dir)
        
        if not figures:
            # No images, return zero vector 
            return np.zeros(self.output_dim, dtype=np.float32)
        
        self._load_models()
        
        # Process each image
        img_features = []
        weights = []
        
        for fig in figures:
            # Encode image
            img_feat = self.encode_image(fig['img_path'])
            
            # Compute α weight (image-caption match)
            alpha = self.compute_alpha(img_feat, fig['caption'])
            
            # Compute β weight (image-topic relevance) 
            beta = self.compute_beta(img_feat, title, abstract, keywords)
            
            # Combined weight 
            weight = self.compute_combined_weight(alpha, beta)
            
            img_features.append(img_feat)
            weights.append(weight)
        
        # Filter outliers 
        features_with_weights = [
            {'feature': f, 'weight': w}
            for f, w in zip(img_features, weights)
        ]
        filtered = self.filter_outliers(features_with_weights)
        
        filtered_features = [x['feature'] for x in filtered]
        filtered_weights = [x['weight'] for x in filtered]
        
        # Adaptive aggregation 
        aggregated = self.adaptive_aggregate(filtered_features, filtered_weights)
        
        # Project to output dimension 
        x = torch.tensor(aggregated, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            projected = self.projection(x)
        h_vis = projected.squeeze(0).numpy()
        
        # L2 normalization 
        h_vis = h_vis / (np.linalg.norm(h_vis) + 1e-8)
        
        return h_vis.astype(np.float32)
    
    def process_file(
        self,
        md_path: str,
        title: str = "",
        abstract: str = "",
        keywords: Optional[List[str]] = None
    ) -> np.ndarray:

        md_path = Path(md_path)
        md_dir = str(md_path.parent)
        
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.process_single(content, md_dir, title, abstract, keywords)
    
    def batch_process(
        self,
        md_dir: str,
        output_dir: str,
        excel_path: Optional[str] = None,
        file_pattern: str = "*.md"
    ) -> Tuple[np.ndarray, List[str]]:

        import pandas as pd
        
        md_dir = Path(md_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Load metadata if available 
        meta_data = {}
        if excel_path and Path(excel_path).exists():
            df = pd.read_excel(excel_path)
            for _, row in df.iterrows():
                paper_id = str(row.get('MatchID', ''))
                meta_data[paper_id] = {
                    'title': str(row.get('Title', '')),
                    'abstract': str(row.get('Abstract', '')),
                    'keywords': str(row.get('Keywords', '')).split(',')
                }
        
        md_files = list(md_dir.glob(file_pattern))
        logger.info(f"Found {len(md_files)} Markdown files")
        
        features = []
        ids = []
        
        for i, md_file in enumerate(md_files):
            try:
                paper_id = md_file.stem
                meta = meta_data.get(paper_id, {})
                
                h_vis = self.process_file(
                    str(md_file),
                    title=meta.get('title', ''),
                    abstract=meta.get('abstract', ''),
                    keywords=meta.get('keywords', [])
                )
                features.append(h_vis)
                ids.append(paper_id)
                
                np.save(output_dir / f"{paper_id}_hvis.npy", h_vis)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(md_files)}...")
                    
            except Exception as e:
                logger.error(f"Failed to process {md_file.name}: {e}")
        
        feature_matrix = np.stack(features)
        logger.info(f"Batch processing complete, total {len(features)} theses, dimension: {feature_matrix.shape}")
        
        return feature_matrix, ids
    
    def get_output_dim(self) -> int:

        return self.output_dim
    
    def get_projection_layer(self) -> nn.Module:

        return self.projection
