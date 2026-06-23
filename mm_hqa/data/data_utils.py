"""
Data Utilities 

Contains utility functions for data splitting, feature alignment, etc. 
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import logging

logger = logging.getLogger(__name__)


def split_data(
    scores: np.ndarray,
    ids: List[str],
    method: str = 'kfold',
    n_splits: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False
) -> List[Tuple[List[int], List[int]]]:
    """
    Data splitting 
    
    Args:
        scores: Score array 
        ids: Sample ID list 
        method: Splitting method 
        n_splits: Number of K folds 
        test_size: Test set ratio (holdout method) 
        random_state: Random seed 
        stratify: Whether to use stratified sampling 
    
    Returns:
        List of split results, each element is (train_indices, test_indices) 
    """
    n_samples = len(scores)
    
    if method == 'kfold':
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(kf.split(np.arange(n_samples)))
        logger.info(f"Using K-Fold split, {n_splits} folds")
        
    elif method == 'stratified_kfold':
        # Bin scores for stratification 
        score_bins = pd.qcut(scores, q=min(n_splits, 10), labels=False, duplicates='drop')
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(skf.split(np.arange(n_samples), score_bins))
        logger.info(f"Using Stratified K-Fold split, {n_splits} folds")
        
    elif method == 'holdout':
        if stratify:
            score_bins = pd.qcut(scores, q=10, labels=False, duplicates='drop')
            train_idx, test_idx = train_test_split(
                np.arange(n_samples),
                test_size=test_size,
                random_state=random_state,
                stratify=score_bins
            )
        else:
            train_idx, test_idx = train_test_split(
                np.arange(n_samples),
                test_size=test_size,
                random_state=random_state
            )
        splits = [(train_idx, test_idx)]
        logger.info(f"Using Holdout split, train: {len(train_idx)}, test: {len(test_idx)}")
        
    else:
        raise ValueError(f"Unknown splitting method: {method}")
    
    return splits


def align_features(
    feature_dir: str,
    score_file: str,
    output_dir: Optional[str] = None,
    id_column: str = 'MatchID',
    score_column: str = 'Score'
) -> Tuple[List[str], np.ndarray]:
    """
    Align feature files and score files 
    
    Args:
        feature_dir: Feature file directory 
        score_file: Score file path 
        output_dir: Output directory (optional, for saving aligned file list) 
        id_column: ID column name 
        score_column: Score column name 
    
    Returns:
        (Aligned ID list, aligned score array) 
    """
    feature_dir = Path(feature_dir)
    
    # Load scores 
    if score_file.endswith('.xlsx') or score_file.endswith('.xls'):
        df = pd.read_excel(score_file)
    else:
        df = pd.read_csv(score_file)
    
    # Find all feature files 
    feature_files = list(feature_dir.glob('*.npy'))
    
    # Extract all paper_ids 
    paper_ids = set()
    for f in feature_files:
        # File name format: {id}_{modality}.npy 
        parts = f.stem.split('_')
        if len(parts) >= 2:
            paper_id = '_'.join(parts[:-1])  # Handle IDs with underscores 
            paper_ids.add(paper_id)
    
    # Align 
    aligned_ids = []
    aligned_scores = []
    
    for _, row in df.iterrows():
        paper_id = str(row[id_column])
        if paper_id in paper_ids:
            aligned_ids.append(paper_id)
            aligned_scores.append(float(row[score_column]))
    
    logger.info(f"Feature alignment complete, original samples: {len(df)}, aligned: {len(aligned_ids)}")
    
    # Save alignment results 
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        aligned_df = pd.DataFrame({
            id_column: aligned_ids,
            score_column: aligned_scores
        })
        aligned_df.to_csv(output_dir / 'aligned_scores.csv', index=False)
        logger.info(f"Alignment results saved to {output_dir / 'aligned_scores.csv'}")
    
    return aligned_ids, np.array(aligned_scores)


def compute_feature_stats(
    feature_dir: str,
    modality_prefix: str,
    output_dir: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Compute feature statistics (mean, std) 
    
    Args:
        feature_dir: Feature file directory 
        modality_prefix: Modality prefix
        output_dir: Output directory (optional) 
    
    Returns:
        Statistics dictionary
    """
    feature_dir = Path(feature_dir)
    feature_files = list(feature_dir.glob(f"*_{modality_prefix}.npy"))
    
    if not feature_files:
        logger.warning(f"No {modality_prefix} feature files found")
        return {}
    
    # Load all features
    features = []
    for f in feature_files:
        feat = np.load(f)
        features.append(feat)
    
    features = np.stack(features)
    
    # Compute statistics
    stats = {
        'mean': features.mean(axis=0),
        'std': features.std(axis=0),
        'min': features.min(axis=0),
        'max': features.max(axis=0),
        'shape': features.shape
    }
    
    logger.info(f"{modality_prefix} feature stats: shape={features.shape}, "
               f"mean={features.mean():.4f}, std={features.std():.4f}")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        np.savez(output_dir / f"{modality_prefix}_stats.npz", **stats)
    
    return stats


def normalize_features(
    feature_dir: str,
    modality_prefix: str,
    stats: Dict[str, np.ndarray],
    output_dir: str,
    method: str = 'zscore'
) -> None:
    """
    Normalize features 
    
    Args:
        feature_dir: Input feature directory 
        modality_prefix: Modality prefix 
        stats: Statistics information 
        output_dir: Output directory 
        method: Normalization method 
    """
    feature_dir = Path(feature_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    feature_files = list(feature_dir.glob(f"*_{modality_prefix}.npy"))
    
    for f in feature_files:
        feat = np.load(f)
        
        if method == 'zscore':
            normalized = (feat - stats['mean']) / (stats['std'] + 1e-8)
        elif method == 'minmax':
            normalized = (feat - stats['min']) / (stats['max'] - stats['min'] + 1e-8)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        np.save(output_dir / f.name, normalized.astype(np.float32))
    
    logger.info(f"{modality_prefix} feature normalization complete, total {len(feature_files)} files")
