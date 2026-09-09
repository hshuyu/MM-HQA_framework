"""
Hyperparameter Search Script 

Grid search for optimal hyperparameter combinations, including:
  - Model architecture: hidden_dim, dropout
  - Optimizer: lr, weight_decay, feature_scale, batch_size
  - Loss function: ranking_weight (lambda), ranking_margin (xi)

Supports three search modes:
  - Default: joint search over all hyperparameters
  - --only-ranking: search only loss function hyperparameters (lambda, margin)
  - --only-model: search only model/optimizer hyperparameters

Usage:
    python experiments/hyperparameter_search.py --config configs/config.yaml \
        --feature_dir ./data/features --score_file ./data/scores.xlsx

    # Search only ranking loss hyperparameters 
    python experiments/hyperparameter_search.py --config configs/config.yaml \
        --feature_dir ./data/features --score_file ./data/scores.xlsx --only-ranking

    # Quick search 
    python experiments/hyperparameter_search.py --config configs/config.yaml \
        --feature_dir ./data/features --score_file ./data/scores.xlsx --quick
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

logger = logging.getLogger(__name__)


# Search Space Definitions 
# Model & optimizer hyperparameters 
MODEL_PARAMS = {
    'hidden_dim': [64, 128, 256],
    'dropout': [0.3, 0.5, 0.7],
    'lr': [1e-3, 2e-3, 5e-3],
    'weight_decay': [1e-4, 1e-3, 1e-2],
    'feature_scale': [1.0, 10.0, 20.0],
    'batch_size': [16, 32, 64],
}

# Ranking loss hyperparameters 
# ranking_weight = 0.0 corresponds to pure MSE baseline (ranking disabled)
RANKING_PARAMS = {
    'ranking_weight': [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
    'ranking_margin': [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
}

# Quick search space (reduced for debugging / small datasets)
MODEL_PARAMS_QUICK = {
    'hidden_dim': [128, 256],
    'dropout': [0.3, 0.5],
    'lr': [1e-3, 2e-3],
    'weight_decay': [1e-4, 1e-3],
    'feature_scale': [1.0, 10.0],
    'batch_size': [32, 64],
}

RANKING_PARAMS_QUICK = {
    'ranking_weight': [0.0, 0.1, 0.3, 0.5, 1.0],
    'ranking_margin': [0.2, 0.5, 1.0],
}


def get_search_space(
    quick: bool = False,
    only_ranking: bool = False,
    only_model: bool = False
) -> dict:
    """
    Get the search space based on mode flags 

    Args:
        quick: Use reduced search space 
        only_ranking: Search only ranking loss params 
        only_model: Search only model/optimizer params 

    Returns:
        Search space dictionary 
    """
    if quick:
        model_params = MODEL_PARAMS_QUICK
        ranking_params = RANKING_PARAMS_QUICK
    else:
        model_params = MODEL_PARAMS
        ranking_params = RANKING_PARAMS

    if only_ranking:
        return ranking_params
    elif only_model:
        return model_params
    else:
        # Joint search: combine both 
        space = {}
        space.update(model_params)
        space.update(ranking_params)
        return space


def apply_params_to_config(config: dict, params: dict) -> dict:
    """
    Apply a single hyperparameter combination to the base config 

    Args:
        config: Base configuration 
        params: Hyperparameter dictionary 

    Returns:
        Updated configuration 
    """
    config = deepcopy(config)

    # Model architecture 
    if 'hidden_dim' in params:
        config['fusion']['head']['hidden_dims'] = [
            params['hidden_dim'],
            params['hidden_dim'] // 2
        ]

    if 'dropout' in params:
        config['fusion']['head']['dropout'] = params['dropout']

    # Optimizer 
    if 'lr' in params:
        config['training']['learning_rate'] = params['lr']

    if 'weight_decay' in params:
        config['training']['weight_decay'] = params['weight_decay']

    if 'feature_scale' in params:
        config['training']['feature_scale'] = params['feature_scale']

    if 'batch_size' in params:
        config['training']['batch_size'] = params['batch_size']

    # Loss function 
    if 'ranking_weight' in params:
        lam = params['ranking_weight']
        if lam == 0.0:
            # Pure MSE baseline 
            config['training']['loss'] = 'mse'
        else:
            config['training']['loss'] = 'mse_ranking'
            margin = params.get('ranking_margin', 0.5)
            config['training']['ranking'] = {
                'weight': lam,
                'margin': margin
            }

    return config


def generate_configs(base_config: dict, search_space: dict) -> list:
    """
    Generate configurations for all hyperparameter combinations 

    Args:
        base_config: Base configuration 
        search_space: Search space dictionary 

    Returns:
        List of (params, config) tuples 
    """
    keys = list(search_space.keys())
    values = list(search_space.values())

    configs = []
    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        config = apply_params_to_config(base_config, params)
        configs.append((params, config))

    return configs


def make_experiment_name(params: dict) -> str:
    """
    Generate a readable experiment name from parameters 

    Args:
        params: Hyperparameter dictionary 

    Returns:
        Experiment name string 
    """
    parts = []
    for k, v in params.items():
        if isinstance(v, float):
            parts.append(f'{k}={v:.3f}')
        else:
            parts.append(f'{k}={v}')
    return '_'.join(parts)


def run_hyperparameter_search(
    config_path: str,
    feature_dir: str,
    score_file: str,
    output_dir: str,
    device: str = None,
    search_space: dict = None,
    monitor: str = 'pearson',
    id_column: str = 'MatchID',
    score_column: str = 'Score'
):
    """
    Run hyperparameter search 

    Args:
        config_path: Path to config file 
        feature_dir: Feature directory 
        score_file: Score file 
        output_dir: Output directory 
        device: Device 
        search_space: Search space 
        monitor: Metric to monitor 
        id_column: ID column name in score file 
        score_column: Score column name in score file 

    Returns:
        Best_params
    """
    # Load base config 
    base_config = load_config(config_path).to_dict()

    # Use default joint search space if not specified 
    if search_space is None:
        search_space = get_search_space()

    # Generate all configurations 
    configs = generate_configs(base_config, search_space)
    logger.info(f"Total {len(configs)} hyperparameter combinations to search")
    logger.info(f"Search parameters: {list(search_space.keys())}")

    # Create dataset 
    ablation_config = base_config.get('ablation', {})
    dataset = MultimodalDataset(
        feature_dir=feature_dir,
        score_file=score_file,
        id_column=id_column,
        score_column=score_column,
        use_text=ablation_config.get('use_text', True),
        use_vis=ablation_config.get('use_vis', True),
        use_logic=ablation_config.get('use_logic', True),
        use_meta=ablation_config.get('use_meta', True)
    )
    logger.info(f"Dataset loaded, size={len(dataset)}")

    # Determine optimization direction 
    higher_is_better = monitor in ['pearson', 'spearman', 'r2']

    # Run each configuration
    results = []
    best_score = -float('inf') if higher_is_better else float('inf')
    best_params = None

    for i, (params, config) in enumerate(configs):
        exp_name = make_experiment_name(params)
        logger.info(f"\n{'='*70}")
        logger.info(f"Configuration{i+1}/{len(configs)}: {exp_name}")
        logger.info(f"Parameters: {params}")
        logger.info(f"{'='*70}")

        # Set output directory 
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
            is_better = (current_score > best_score) if higher_is_better else (current_score < best_score)

            if is_better:
                best_score = current_score
                best_params = params.copy()
                logger.info(f"Best configuration："
                            f"{monitor} = {best_score:.4f}")

            logger.info(f"Configuration {i+1} completed, "
                        f"{monitor} = {current_score:.4f}")

        except Exception as e:
            logger.error(f"Configuration {i+1} failed: {e}")
            # Record failure
            row = params.copy()
            row['status'] = f'failed: {str(e)}'
            results.append(row)
            continue

    # Save results
    results_df = pd.DataFrame(results)
    if not results_df.empty and monitor in results_df.columns:
        results_df = results_df.sort_values(monitor, ascending=not higher_is_better)

    output_path = Path(output_dir) / 'hyperparameter_results.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    # Print summary
    logger.info(f"\n{'='*70}")
    logger.info("HYPERPARAMETER SEARCH COMPLETED")
    logger.info(f"{'='*70}")
    logger.info(f"Best parameters: {best_params}")
    logger.info(f"Best {monitor}: {best_score:.4f}")
    logger.info(f"Results saved to: {output_path}")

    # Print Top 10
    if not results_df.empty and monitor in results_df.columns:
        display_cols = [c for c in search_space.keys() if c in results_df.columns]
        display_cols += [c for c in ['pearson', 'spearman', 'mae', 'rmse', 'r2'] if c in results_df.columns]
        print("\n" + "=" * 100)
        print("Hyperparameter Search Results Top 10")
        print("=" * 100)
        print(results_df[display_cols].head(10).to_string(index=False))
        print("=" * 100)

    return results_df, best_params


def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(
        description='Hyperparameter search for MM-HQA'
    )
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='Directory containing pre-extracted features')
    parser.add_argument('--score_file', type=str, required=True,
                        help='Path to score file')
    parser.add_argument('--id_column', type=str, default='MatchID',
                        help='ID column name in score file')
    parser.add_argument('--score_column', type=str, default='Score',
                        help='Score column name in score file')
    parser.add_argument('--output_dir', type=str, default='./hp_search_outputs',
                        help='Output directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--monitor', type=str, default='pearson',
                        choices=['pearson', 'spearman', 'mae', 'rmse', 'r2'],
                        help='Metric to monitor')
    parser.add_argument('--quick', action='store_true',
                        help='Quick search with smaller search space')

    # Search mode
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--only-ranking', action='store_true',
                             help='Search only ranking loss hyperparameters (lambda, margin)')
    mode_group.add_argument('--only-model', action='store_true',
                             help='Search only model/optimizer hyperparameters')

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Determine search space 
    search_space = get_search_space(
        quick=args.quick,
        only_ranking=args.only_ranking,
        only_model=args.only_model
    )

    mode_desc = "joint (all params)" if not (args.only_ranking or args.only_model) else \
                "ranking only" if args.only_ranking else "model only"
    logger.info(f"Search mode: {mode_desc}")
    logger.info(f"Search space: {list(search_space.keys())}")
    total_combos = 1
    for v in search_space.values():
        total_combos *= len(v)
    logger.info(f"Total combinations: {total_combos}")

    # Run hyperparameter search
    run_hyperparameter_search(
        config_path=args.config,
        feature_dir=args.feature_dir,
        score_file=args.score_file,
        output_dir=args.output_dir,
        device=args.device,
        search_space=search_space,
        monitor=args.monitor,
        id_column=args.id_column,
        score_column=args.score_column
    )


if __name__ == '__main__':
    main()
