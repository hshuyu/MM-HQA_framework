"""
Multimodal Dataset

Loads pre-extracted four-modality features for training and evaluation. 
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class MultimodalDataset(Dataset):
    """
    Multimodal Dataset
    
    Loads pre-extracted four-modality features (npy format) and corresponding score labels. 
    Supports partial modality missing. 
    """
    
    def __init__(
        self,
        feature_dir: str,
        score_file: str,
        id_column: str = 'MatchID',
        score_column: str = 'Score',
        use_text: bool = True,
        use_vis: bool = True,
        use_logic: bool = True,
        use_meta: bool = True,
        text_prefix: str = 'htext',
        vis_prefix: str = 'hvis',
        logic_prefix: str = 'hlogic',
        meta_prefix: str = 'hmeta'
    ):
        """
        Initialize multimodal dataset 
        
        Args:
            feature_dir: Feature file directory 
            score_file: Score file path (Excel or CSV) 
            id_column: ID column name 
            score_column: Score column name 
            use_*: Whether to use each modality 
            *_prefix: Prefix of each modality feature file
        """
        self.feature_dir = Path(feature_dir)
        self.use_text = use_text
        self.use_vis = use_vis
        self.use_logic = use_logic
        self.use_meta = use_meta
        
        self.text_prefix = text_prefix
        self.vis_prefix = vis_prefix
        self.logic_prefix = logic_prefix
        self.meta_prefix = meta_prefix
        
        # Load scores 
        if score_file.endswith('.xlsx') or score_file.endswith('.xls'):
            self.score_df = pd.read_excel(score_file)
        else:
            self.score_df = pd.read_csv(score_file)
        
        # Filter samples with feature files
        self.valid_ids = []
        self.scores = []
        
        for _, row in self.score_df.iterrows():
            paper_id = str(row[id_column])
            score = float(row[score_column])
            
            # Check if at least one modality feature file exists
            has_any = False
            if use_text and (self.feature_dir / f"{paper_id}_{text_prefix}.npy").exists():
                has_any = True
            if use_vis and (self.feature_dir / f"{paper_id}_{vis_prefix}.npy").exists():
                has_any = True
            if use_logic and (self.feature_dir / f"{paper_id}_{logic_prefix}.npy").exists():
                has_any = True
            if use_meta and (self.feature_dir / f"{paper_id}_{meta_prefix}.npy").exists():
                has_any = True
            
            if has_any:
                self.valid_ids.append(paper_id)
                self.scores.append(score)
        
        logger.info(f"Dataset initialized, valid samples: {len(self.valid_ids)}")
        logger.info(f"  Score range: [{min(self.scores):.2f}, {max(self.scores):.2f}]")
        logger.info(f"  Mean score: {np.mean(self.scores):.2f} ± {np.std(self.scores):.2f}")
    
    def __len__(self) -> int:
        """
        Return dataset size 
        """
        return len(self.valid_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample
        
        Args:
            idx: Sample index 
        
        Returns:
            Dictionary containing each modality feature and score 
        """
        paper_id = self.valid_ids[idx]
        score = self.scores[idx]
        
        sample = {
            'paper_id': paper_id,
            'score': torch.tensor(score, dtype=torch.float32)
        }
        
        # Load each modality feature 
        if self.use_text:
            text_path = self.feature_dir / f"{paper_id}_{self.text_prefix}.npy"
            if text_path.exists():
                sample['h_text'] = torch.from_numpy(np.load(text_path)).float()
            else:
                sample['h_text'] = torch.zeros(768, dtype=torch.float32)
        
        if self.use_vis:
            vis_path = self.feature_dir / f"{paper_id}_{self.vis_prefix}.npy"
            if vis_path.exists():
                sample['h_vis'] = torch.from_numpy(np.load(vis_path)).float()
            else:
                sample['h_vis'] = torch.zeros(768, dtype=torch.float32)
        
        if self.use_logic:
            logic_path = self.feature_dir / f"{paper_id}_{self.logic_prefix}.npy"
            if logic_path.exists():
                sample['h_logic'] = torch.from_numpy(np.load(logic_path)).float()
            else:
                sample['h_logic'] = torch.zeros(32, dtype=torch.float32)
        
        if self.use_meta:
            meta_path = self.feature_dir / f"{paper_id}_{self.meta_prefix}.npy"
            if meta_path.exists():
                sample['h_meta'] = torch.from_numpy(np.load(meta_path)).float()
            else:
                sample['h_meta'] = torch.zeros(512, dtype=torch.float32)
        
        return sample
    
    def get_all_scores(self) -> np.ndarray:
        """
        Get all scores 
        """
        return np.array(self.scores)
    
    def get_all_ids(self) -> List[str]:
        """
        Get all sample IDs 
        """
        return self.valid_ids.copy()


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function 
    
    Args:
        batch: Batch data list 
    
    Returns:
        Concatenated batch data 
    """
    batch_dict = {}
    
    keys = set()
    for sample in batch:
        keys.update(sample.keys())
    
    for key in keys:
        if key == 'paper_id':
            batch_dict[key] = [sample[key] for sample in batch]
        else:
            batch_dict[key] = torch.stack([sample[key] for sample in batch])
    
    return batch_dict
