"""
Prediction Script

Predict quality score for a single thesis. 
"""
import os
import sys
import argparse
import logging
import numpy as np
import torch
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mm_hqa.model import MMHQAModel
from mm_hqa.utils.config import load_config


def load_feature(feature_path: str) -> torch.Tensor:
    """
    Load feature file 
    
    Args:
        feature_path: Path to feature file
    
    Returns:
        Feature tensor 
    """
    if Path(feature_path).exists():
        return torch.from_numpy(np.load(feature_path)).float()
    return None


def main():
    """
    Main prediction function 
    """
    parser = argparse.ArgumentParser(description='Predict thesis quality score')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--text_feature', type=str, default=None,
                        help='Path to text feature (.npy)')
    parser.add_argument('--vis_feature', type=str, default=None,
                        help='Path to visual feature (.npy)')
    parser.add_argument('--logic_feature', type=str, default=None,
                        help='Path to logic feature (.npy)')
    parser.add_argument('--meta_feature', type=str, default=None,
                        help='Path to meta feature (.npy)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    args = parser.parse_args()
    
    # Setup logging 
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # Device 
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Load config 
    logger.info(f"Loading config : {args.config}")
    config = load_config(args.config)
    config_dict = config.to_dict()
    
    # Check which modalities have input 
    has_text = args.text_feature is not None
    has_vis = args.vis_feature is not None
    has_logic = args.logic_feature is not None
    has_meta = args.meta_feature is not None
    
    if not any([has_text, has_vis, has_logic, has_meta]):
        logger.error("At least one modality feature is required")
        return
    
    # Update ablation settings in config 
    ablation = config_dict.get('ablation', {})
    ablation['use_text'] = has_text
    ablation['use_vis'] = has_vis
    ablation['use_logic'] = has_logic
    ablation['use_meta'] = has_meta
    config_dict['ablation'] = ablation
    
    # Create model 
    logger.info("Creating model...")
    model = MMHQAModel(config_dict)
    model.to(device)
    
    # Load model weights 
    logger.info(f"Loading model weights : {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    # Load features 
    h_text = load_feature(args.text_feature) if has_text else None
    h_vis = load_feature(args.vis_feature) if has_vis else None
    h_logic = load_feature(args.logic_feature) if has_logic else None
    h_meta = load_feature(args.meta_feature) if has_meta else None
    
    # Predict 
    logger.info("Making prediction...")
    with torch.no_grad():
        if h_text is not None:
            h_text = h_text.unsqueeze(0).to(device)
        if h_vis is not None:
            h_vis = h_vis.unsqueeze(0).to(device)
        if h_logic is not None:
            h_logic = h_logic.unsqueeze(0).to(device)
        if h_meta is not None:
            h_meta = h_meta.unsqueeze(0).to(device)
        
        prediction = model(h_text, h_vis, h_logic, h_meta).squeeze().item()
    
    # Output results
    print("\n" + "=" * 60)
    print("Prediction Result")
    print("=" * 60)
    print(f"  Predicted Score : {prediction:.4f}")
    print(f"  Enabled Modalities : {model.get_enabled_modalities()}")
    print("=" * 60)


if __name__ == '__main__':
    main()
