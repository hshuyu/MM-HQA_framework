"""
Hyperparameter Search Script 

Grid search for optimal hyperparameter combinations. 
"""
import os
import sys
import argparse
import logging
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from copy import deepcopy

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mm_hqa.data.dataset import MultimodalDataset
from mm_hqa.trainer import MMHQATrainer
from mm_hqa.utils.config import load_config

# Default search space 
DEFAULT_SEARCH_SPACE = {
    'hidden_dim': [64, 128, 256],
    'dropout': [0.3, 0.5, 0.7],
    'lr': [1e-3, 2e-3, 5e-3],
    'weight_decay': [1e-4, 1e-3, 1e-2],
    'feature_scale': [1.0, 10.0, 20.0],
    'batch_size': [16, 32, 64],
}


def generate_configs(base_config: dict, search_space: dict) -> list:
    """
    Generate configurations for all hyperparameter combinations 
    
    Args:
        base_config: Base configuration 
        search_space: Search space 
    
    Returns:
        List of (params, config) tuples 
    """
    keys = list(search_space.keys())
    values = list(search_space.values())
    
    configs = []
    for combo in itertools.product(*values):
        config = deepcopy(base_config)
        params = dict(zip(keys, combo))
        
        # Update config 
        if 'hidden_dim' in params:
            config['fusion']['head']['hidden_dims'] = [params['hidden_dim'], params['hidden_dim'] // 2]
        
        if 'dropout' in params:
            config['fusion']['head']['dropout'] = params['dropout']
        
        if 'lr' in params:
            config['training']['learning_rate'] = params['lr']
        
        if 'weight_decay' in params:
            config['training']['weight_decay'] = params['weight_decay']
        
        if 'feature_scale' in params:
            config['training']['feature_scale'] = params['feature_scale']
        
        if 'batch_size' in params:
            config['training']['batch_size'] = params['batch_size']
        
        configs.append((params, config))
    
    return configs


def run_hyperparameter_search(
    config_path: str,
    feature_dir: str,
    score_file: str,
    output_dir: str,
    device: str = None,
    search_space: dict = None,
    monitor: str = 'pearson'
):
    """
    Run hyperparameter search 
    
    Args:
        config_path: Path to config file 
        feature_dir: Feature directory 
        score_file: Score file 
        output_dir: Output directory 
        device: Device 
        search_space: Search space (None for default) 
        monitor: Metric to monitor 
    
    Returns:
        Tuple of (results_df, best_params) 
    """
    logger = logging.getLogger(__name__)
    
    # Load base config 
    base_config = load_config(config_path).to_dict()
    
    # Use default search space 
    if search_space is None:
        search_space = DEFAULT_SEARCH_SPACE
    
    # Generate all configurations 
    configs = generate_configs(base_config, search_space)
    logger.info(f"Total {len(configs)} hyperparameter combinations to search")
    
    # Create dataset (only once)
    ablation_config = base_config.get('ablation', {})
    dataset = MultimodalDataset(
        feature_dir=feature_dir,
        score_file=score_file,
        use_text=ablation_config.get('use_text', True),
        use_vis=ablation_config.get('use_vis', True),
        use_logic=ablation_config.get('use_logic', True),
        use_meta=ablation_config.get('use_meta', True)
    )
    
    # Run each configuration
    results = []
    best_score = -float('inf')
    best_params = None
    
    for i, (params, config) in enumerate(configs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Configuration {i+1}/{len(configs)}")
        logger.info(f"Parameters: {params}")
        logger.info(f"{'='*60}")
        
        # Set output directory
        exp_name = '_'.join([f'{k}={v}' for k, v in params.items()])
        exp_output_dir = Path(output_dir) / exp_name
        config['training']['output_dir'] = str(exp_output_dir)
        
        # Create trainer
        trainer = MMHQATrainer(config, device=device)
        
        # Train 
        try:
            result = trainer.train(dataset)
            
            # Record results 
            row = params.copy()
            for metric, value in result['overall_metrics'].items():
                row[metric] = value
            
            # Add fold averages
            for metric, value in result['avg_metrics'].items():
                row[f'avg_{metric}'] = value
            
            results.append(row)
            
            # Check if best 
            current_score = result['overall_metrics'][monitor]
            if current_score > best_score:
                best_score = current_score
                best_params = params.copy()
                logger.info(f"New best configuration! {monitor} = {best_score:.4f}")
            
            logger.info(f"Configuration {i+1} completed {i+1}, {monitor} = {current_score:.4f}")
            
        except Exception as e:
            logger.error(f"Configuration {i+1} failed {i+1}: {e}")
            continue
    
    # Save results 
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(monitor, ascending=False)
    
    output_path = Path(output_dir) / 'hyperparameter_results.csv'
    results_df.to_csv(output_path, index=False)
    
    logger.info(f"\n{'='*60}")
    logger.info("Hyperparameter search completed!")
    logger.info(f"Best parameters: {best_params}")
    logger.info(f"Best {monitor}: {best_score:.4f}")
    logger.info(f"Results saved to: {output_path}")
    logger.info(f"{'='*60}")
    
    # Print Top 10 
    print("\n" + "=" * 80)
    print("Hyperparameter Search Results Top 10")
    print("=" * 80)
    print(results_df.head(10).to_string(index=False))
    print("=" * 80)
    
    return results_df, best_params


def main():
    """
    Main function 
    """
    parser = argparse.ArgumentParser(description='Hyperparameter search for MM-HQA')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='Directory containing pre-extracted features')
    parser.add_argument('--score_file', type=str, required=True,
                        help='Path to score file (Excel or CSV)')
    parser.add_argument('--output_dir', type=str, default='./hp_search_outputs',
                        help='Output directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--monitor', type=str, default='pearson',
                        help='Metric to monitor')
    parser.add_argument('--quick', action='store_true',
                        help='Quick search with smaller search space')
    args = parser.parse_args()
    
    # Setup logging 
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Quick search 
    search_space = None
    if args.quick:
        search_space = {
            'hidden_dim': [128, 256],
            'dropout': [0.3, 0.5],
            'lr': [1e-3, 2e-3],
            'weight_decay': [1e-4, 1e-3],
            'feature_scale': [1.0, 10.0],
            'batch_size': [32, 64],
        }
    
    # Run hyperparameter search
    run_hyperparameter_search(
        config_path=args.config,
        feature_dir=args.feature_dir,
        score_file=args.score_file,
        output_dir=args.output_dir,
        device=args.device,
        search_space=search_space,
        monitor=args.monitor
    )


if __name__ == '__main__':
    main()
