"""
Evaluation Script 

Evaluate a trained MM-HQA model on test data. 
"""
import os
import sys
import argparse
import logging
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mm_hqa.data.dataset import MultimodalDataset
from mm_hqa.trainer import MMHQATrainer
from mm_hqa.utils.config import load_config
from mm_hqa.utils.metrics import compute_metrics, print_metrics


def main():
    """
    Main evaluation function 
    """
    parser = argparse.ArgumentParser(description='Evaluate MM-HQA model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='Directory containing pre-extracted features')
    parser.add_argument('--score_file', type=str, required=True,
                        help='Path to score file (Excel or CSV)')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--output_dir', type=str, default='./eval_outputs',
                        help='Output directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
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
    
    # Create dataset 
    logger.info(f"Creating dataset...")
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
    
    # Evaluate 
    logger.info(f"Loading model : {args.model_path}")
    results = trainer.evaluate(dataset, model_path=args.model_path)
    
    # Save results 
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    np.savez(
        output_dir / 'eval_predictions.npz',
        predictions=results['predictions'],
        targets=results['targets'],
        ids=np.array(results['ids'])
    )
    
    # Print results 
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print_metrics(results['metrics'], prefix='  ')
    print("=" * 60)
    
    logger.info(f"Evaluation complete, results saved to : {args.output_dir}")


if __name__ == '__main__':
    main()
