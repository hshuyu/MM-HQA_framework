"""
Ablation Study Script 

Test the impact of different modality combinations on model performance. 
"""
import os
import sys
import argparse
import logging
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from copy import deepcopy

# Add project root to path 
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mm_hqa.data.dataset import MultimodalDataset
from mm_hqa.trainer import MMHQATrainer
from mm_hqa.utils.config import load_config

# Ablation study configurations: various modality combinations 
ABLATION_CONFIGS = {
    'full': {'use_text': True, 'use_vis': True, 'use_logic': True, 'use_meta': True},
    'text_only': {'use_text': True, 'use_vis': False, 'use_logic': False, 'use_meta': False},
    'vis_only': {'use_text': False, 'use_vis': True, 'use_logic': False, 'use_meta': False},
    'logic_only': {'use_text': False, 'use_vis': False, 'use_logic': True, 'use_meta': False},
    'meta_only': {'use_text': False, 'use_vis': False, 'use_logic': False, 'use_meta': True},
    'text_vis': {'use_text': True, 'use_vis': True, 'use_logic': False, 'use_meta': False},
    'text_logic': {'use_text': True, 'use_vis': False, 'use_logic': True, 'use_meta': False},
    'text_meta': {'use_text': True, 'use_vis': False, 'use_logic': False, 'use_meta': True},
    'vis_logic': {'use_text': False, 'use_vis': True, 'use_logic': True, 'use_meta': False},
    'vis_meta': {'use_text': False, 'use_vis': True, 'use_logic': False, 'use_meta': True},
    'logic_meta': {'use_text': False, 'use_vis': False, 'use_logic': True, 'use_meta': True},
    'text_vis_logic': {'use_text': True, 'use_vis': True, 'use_logic': True, 'use_meta': False},
    'text_vis_meta': {'use_text': True, 'use_vis': True, 'use_logic': False, 'use_meta': True},
    'text_logic_meta': {'use_text': True, 'use_vis': False, 'use_logic': True, 'use_meta': True},
    'vis_logic_meta': {'use_text': False, 'use_vis': True, 'use_logic': True, 'use_meta': True},
    'no_text': {'use_text': False, 'use_vis': True, 'use_logic': True, 'use_meta': True},
    'no_vis': {'use_text': True, 'use_vis': False, 'use_logic': True, 'use_meta': True},
    'no_logic': {'use_text': True, 'use_vis': True, 'use_logic': False, 'use_meta': True},
    'no_meta': {'use_text': True, 'use_vis': True, 'use_logic': True, 'use_meta': False},
}


def run_ablation(
    config_path: str,
    feature_dir: str,
    score_file: str,
    output_dir: str,
    device: str = None,
    ablation_list: list = None
):
    """
    Run ablation study 
    
    Args:
        config_path: Path to config file 
        feature_dir: Feature directory 
        score_file: Score file 
        output_dir: Output directory 
        device: Device 
        ablation_list: List of ablation experiments to run (None for all) 
    
    Returns:
        DataFrame with ablation results 
    """
    logger = logging.getLogger(__name__)
    
    # Load base config 
    base_config = load_config(config_path).to_dict()
    
    # Determine which ablations to run 
    if ablation_list is None:
        ablation_list = list(ABLATION_CONFIGS.keys())
    
    # Run each ablation experiment 
    results = []
    
    for ablation_name in ablation_list:
        if ablation_name not in ABLATION_CONFIGS:
            logger.warning(f"Unknown ablation : {ablation_name}, skipping")
            continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Ablation : {ablation_name}")
        logger.info(f"{'='*60}")
        
        # Create config copy 
        config = deepcopy(base_config)
        config['ablation'] = ABLATION_CONFIGS[ablation_name]
        
        # Set output directory 
        ablation_output_dir = Path(output_dir) / ablation_name
        config['training']['output_dir'] = str(ablation_output_dir)
        
        # Create dataset 
        ablation_config = config['ablation']
        dataset = MultimodalDataset(
            feature_dir=feature_dir,
            score_file=score_file,
            use_text=ablation_config['use_text'],
            use_vis=ablation_config['use_vis'],
            use_logic=ablation_config['use_logic'],
            use_meta=ablation_config['use_meta']
        )
        
        # Create trainer 
        trainer = MMHQATrainer(config, device=device)
        
        # Train 
        try:
            result = trainer.train(dataset)
            
            # Record results 
            row = {
                'ablation': ablation_name,
                'use_text': ablation_config['use_text'],
                'use_vis': ablation_config['use_vis'],
                'use_logic': ablation_config['use_logic'],
                'use_meta': ablation_config['use_meta'],
                'num_modalities': sum([
                    ablation_config['use_text'],
                    ablation_config['use_vis'],
                    ablation_config['use_logic'],
                    ablation_config['use_meta']
                ])
            }
            
            # Add metrics 
            for metric, value in result['overall_metrics'].items():
                row[metric] = value
            
            # Add fold averages and stds 
            for metric, value in result['avg_metrics'].items():
                row[f'avg_{metric}'] = value
            
            results.append(row)
            
            logger.info(f"Ablation {ablation_name} completed {ablation_name}")
            
        except Exception as e:
            logger.error(f"Ablation {ablation_name} failed {ablation_name}: {e}")
            continue
    
    # Save results 
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('pearson', ascending=False)
    
    output_path = Path(output_dir) / 'ablation_results.csv'
    results_df.to_csv(output_path, index=False)
    
    logger.info(f"\n{'='*60}")
    logger.info("Ablation study completed!")
    logger.info(f"Results saved to: {output_path}")
    logger.info(f"{'='*60}")
    
    # Print results 
    print("\n" + "=" * 80)
    print("Ablation Study Results Summary")
    print("=" * 80)
    print(results_df[['ablation', 'num_modalities', 'pearson', 'spearman', 'mae', 'rmse']].to_string(index=False))
    print("=" * 80)
    
    return results_df


def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description='Run ablation study for MM-HQA')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='Directory containing pre-extracted features')
    parser.add_argument('--score_file', type=str, required=True,
                        help='Path to score file (Excel or CSV)')
    parser.add_argument('--output_dir', type=str, default='./ablation_outputs',
                        help='Output directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--ablations', type=str, nargs='+', default=None,
                        help='List of ablation experiments to run')
    parser.add_argument('--single_modalities', action='store_true',
                        help='Only run single modality experiments')
    parser.add_argument('--no_cross_modal', action='store_true',
                        help='Disable cross-modal attention for ablation')
    args = parser.parse_args()
    
    # Setup logging 
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Determine which ablations to run 
    ablation_list = args.ablations
    if args.single_modalities:
        ablation_list = ['text_only', 'vis_only', 'logic_only', 'meta_only']
    
    # Run ablation study 
    run_ablation(
        config_path=args.config,
        feature_dir=args.feature_dir,
        score_file=args.score_file,
        output_dir=args.output_dir,
        device=args.device,
        ablation_list=ablation_list
    )


if __name__ == '__main__':
    main()
