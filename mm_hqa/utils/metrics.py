"""
Evaluation Metrics 

Contains commonly used evaluation metrics for regression tasks. 
"""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from typing import Dict, List, Optional

def mean_absolute_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute Mean Absolute Error (MAE) 
    
    Args:
        predictions: Prediction array 
        targets: Target array 
    
    Returns:
        MAE 
    """
    return np.mean(np.abs(predictions - targets))


def root_mean_squared_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute Root Mean Squared Error (RMSE) 
    
    Args:
        predictions: Prediction array 
        targets: Target array 
    
    Returns:
        RMSE 
    """
    return np.sqrt(np.mean((predictions - targets) ** 2))



def pearson_correlation(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute Pearson correlation coefficient 
    
    Args:
        predictions: Prediction array 
        targets: Target array 
    
    Returns:
        Pearson correlation coefficient 
    """
    if len(predictions) < 2:
        return 0.0
    r, _ = pearsonr(predictions, targets)
    return r if not np.isnan(r) else 0.0


def spearman_correlation(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute Spearman correlation coefficient
    
    Args:
        predictions: Prediction array
        targets: Target array 
    
    Returns:
        Spearman correlation coefficient 
    """
    if len(predictions) < 2:
        return 0.0
    r, _ = spearmanr(predictions, targets)
    return r if not np.isnan(r) else 0.0


def compute_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    metric_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Compute multiple evaluation metrics 
    
    Args:
        predictions: Prediction array 
        targets: Target array 
        metric_names: List of metric names to compute, default is all 
    
    Returns:
        Mapping from metric name to value /
    """
    if metric_names is None:
        metric_names = ['mae', 'rmse', 'pearson', 'spearman']
    
    metrics = {}
    
    for name in metric_names:
        name_lower = name.lower()
        if name_lower in ['pearson', 'pearsonr', 'r']:
            metrics[name] = pearson_correlation(predictions, targets)
        elif name_lower in ['spearman', 'spearmanr', 'rho']:
            metrics[name] = spearman_correlation(predictions, targets)
        elif name_lower in ['mae', 'mean_absolute_error']:
            metrics[name] = mean_absolute_error(predictions, targets)
        elif name_lower in ['rmse', 'root_mean_squared_error']:
            metrics[name] = root_mean_squared_error(predictions, targets)
        else:
            raise ValueError(f"Unknown metric:{name}")
    
    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """
    Print evaluation metrics in formatted way 
    
    Args:
        metrics: Metric dictionary 
        prefix: Prefix string 
    """
    print(f"\n{prefix}{'='*50}")
    for name, value in metrics.items():
        print(f"{prefix}  {name:15s}: {value:.4f}")
    print(f"{prefix}{'='*50}")
