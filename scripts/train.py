"""
Training Script

Train the MM-HQA model with multi-modal features. 
"""
import os
import sys
import argparse
import logging
import yaml
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mm_hqa.data.dataset import MultimodalDataset
from mm_hqa.trainer import MMHQATrainer
from mm_hqa.utils.config import load_config


def main():
    """
    Main training function 
    """
    parser = argparse.ArgumentParser(description='Train MM-HQA model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='Directory containing pre-extracted features')
    parser.add_argument('--score_file', type=str, required=True,
                        help='Path to score file (Excel or CSV)')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--modality', type=str, default='all',
                        choices=['all', 'text', 'vis', 'logic', 'meta',
                                 'text_vis', 'text_logic', 'text_meta',
                                 'vis_logic', 'vis_meta', 'logic_meta'],
                        help='Which modalities to use (for ablation)')
    args = parser.parse_args()
    
    # Setup logging 
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # Load config 
    logger.info(f"Loading config : {args.config}")
    config = load_config(args.config)
    config_dict = config.to_dict()
    
    # Set output directory
    config_dict['training']['output_dir'] = args.output_dir
    
    # Set modalities (ablation study) 
    if args.modality != 'all':
        ablation = config_dict.get('ablation', {})
        ablation['use_text'] = 'text' in args.modality
        ablation['use_vis'] = 'vis' in args.modality
        ablation['use_logic'] = 'logic' in args.modality
        ablation['use_meta'] = 'meta' in args.modality
        config_dict['ablation'] = ablation
        logger.info(f"Ablation mode : {args.modality}")
    
    # Create dataset 
    logger.info(f"Creating dataset...")
    logger.info(f"  Feature directory : {args.feature_dir}")
    logger.info(f"  Score file : {args.score_file}")
    
    ablation_config = config_dict.get('ablation', {})
    dataset = MultimodalDataset(
        feature_dir=args.feature_dir,
        score_file=args.score_file,
        use_text=ablation_config.get('use_text', True),
        use_vis=ablation_config.get('use_vis', True),
        use_logic=ablation_config.get('use_logic', True),
        use_meta=ablation_config.get('use_meta', True)
    )
    
    # Create trainer 
    logger.info("Creating trainer...")
    trainer = MMHQATrainer(config_dict, device=args.device)
    
    # Train 
    logger.info("Starting training...")
    results = trainer.train(dataset)
    
    # Save results 
    logger.info(f"Training complete, results saved to : {args.output_dir}")
    
    # Print final results 
    print("\n" + "=" * 60)
    print("Final Results")
    print("=" * 60)
    for metric, value in results['overall_metrics'].items():
        print(f"  {metric:15s}: {value:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
