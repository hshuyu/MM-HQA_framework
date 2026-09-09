"""
MM-HQA Trainer

Supports multiple validation strategies, learning rate schedulers, early stopping, etc. 
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from tqdm import tqdm

from .model import MMHQAModel
from .data.dataset import MultimodalDataset, collate_fn
from .data.data_utils import split_data
from .utils.metrics import compute_metrics, print_metrics

logger = logging.getLogger(__name__)


class MMHQATrainer:
    
    def __init__(
        self,
        config: Dict,
        model: Optional[MMHQAModel] = None,
        device: Optional[str] = None
    ):
        """
        Initialize trainer 
        
        Args:
            config: Configuration dictionary
            model: Model 
            device: Device 
        """
        self.config = config
        
        # Device 
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        logger.info(f"Using device: {self.device}")
        
        # Model 
        if model is None:
            self.model = MMHQAModel(config)
        else:
            self.model = model
        self.model.to(self.device)
        
        # Training configuration 
        train_config = config.get('training', {})
        self.epochs = train_config.get('epochs', 100)
        self.batch_size = train_config.get('batch_size', 32)
        self.learning_rate = train_config.get('learning_rate', 1e-3)
        self.weight_decay = train_config.get('weight_decay', 1e-4)
        self.grad_clip = train_config.get('grad_clip', 5.0)
        
        # Validation strategy 
        self.validation_strategy = train_config.get('validation_strategy', 'kfold')
        self.n_splits = train_config.get('n_splits', 5)
        self.test_size = train_config.get('test_size', 0.2)
        self.random_state = train_config.get('random_state', 42)
        
        # Optimizer 
        self.optimizer_type = train_config.get('optimizer', 'adamw')
        
        # Learning rate scheduler 
        self.scheduler_type = train_config.get('scheduler', 'onecycle')
        self.scheduler_config = train_config.get('scheduler_config', {})
        
        # Loss function 
        self.loss_type = train_config.get('loss', 'mse')

        # Pairwise Ranking Loss configuration 
        # Total loss = MSE + lambda * L_rank (only used when loss_type == 'mse_ranking')
        ranking_config = train_config.get('ranking', {})
        self.ranking_weight = ranking_config.get('weight', 0.5)  
        self.ranking_margin = ranking_config.get('margin', 0.5)   
        
        # Early stopping
        self.early_stopping = train_config.get('early_stopping', {})
        self.use_early_stopping = self.early_stopping.get('enabled', True)
        self.patience = self.early_stopping.get('patience', 15)
        self.min_delta = self.early_stopping.get('min_delta', 1e-4)
        self.monitor = self.early_stopping.get('monitor', 'val_pearson')
        
        # Evaluation metrics
        self.metric_names = config.get('metrics', ['pearson', 'spearman', 'mae', 'rmse'])
        
        # Output directory 
        self.output_dir = Path(train_config.get('output_dir', './outputs'))
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # History 
        self.history = []
        
        logger.info(f"Trainer initialized")
        logger.info(f"  Validation strategy: {self.validation_strategy}")
        logger.info(f"  Optimizer: {self.optimizer_type}")
        logger.info(f"  LR scheduler: {self.scheduler_type}")
        logger.info(f"  Loss function: {self.loss_type}")
        if self.loss_type == 'mse_ranking':
            logger.info(f"  Ranking loss: lambda={self.ranking_weight}, margin={self.ranking_margin}")
    
    def _get_optimizer(self, model: nn.Module) -> optim.Optimizer:
        """
        Get optimizer
        
        Args:
            model: Model
        
        Returns:
            Optimizer instance 
        """
        if self.optimizer_type == 'adam':
            return optim.Adam(
                model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_type == 'adamw':
            return optim.AdamW(
                model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif self.optimizer_type == 'sgd':
            return optim.SGD(
                model.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_type}")
    
    def _get_scheduler(
        self,
        optimizer: optim.Optimizer,
        steps_per_epoch: int
    ) -> Optional[optim.lr_scheduler._LRScheduler]:
        """
        Get learning rate scheduler 
        
        Args:
            optimizer: Optimizer
            steps_per_epoch: Steps per epoch 
        
        Returns:
            LR scheduler or None 
        """
        if self.scheduler_type == 'none':
            return None
        
        elif self.scheduler_type == 'onecycle':
            max_lr = self.scheduler_config.get('max_lr', self.learning_rate * 10)
            total_steps = self.epochs * steps_per_epoch
            return optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=max_lr,
                total_steps=total_steps,
                pct_start=self.scheduler_config.get('pct_start', 0.3)
            )
        
        elif self.scheduler_type == 'reducelronplateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max' if 'pearson' in self.monitor else 'min',
                factor=self.scheduler_config.get('factor', 0.5),
                patience=self.scheduler_config.get('patience', 5),
                min_lr=self.scheduler_config.get('min_lr', 1e-6)
            )
        
        elif self.scheduler_type == 'steplr':
            return optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.scheduler_config.get('step_size', 30),
                gamma=self.scheduler_config.get('gamma', 0.1)
            )
        
        else:
            raise ValueError(f"Unknown LR scheduler: {self.scheduler_type}")
    
    def _get_loss_fn(self) -> nn.Module:
        """
        Get loss function 
        
        Returns:
            Loss function 
        """
        if self.loss_type == 'mse':
            return nn.MSELoss()
        elif self.loss_type == 'l1':
            return nn.L1Loss()
        elif self.loss_type == 'huber':
            return nn.HuberLoss(delta=1.0)
        else:
            raise ValueError(f"Unknown loss function: {self.loss_type}")

    @staticmethod
    def pairwise_ranking_loss(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        margin: float = 0.5
    ) -> torch.Tensor:
        """
        Compute pairwise ranking loss (margin ranking loss)

        Args:
            predictions: Predicted scores, shape (batch_size,) 
            targets: Ground truth scores, shape (batch_size,) 
            margin: Margin parameter xi, minimum required score gap for correct pairs 

        Returns:
            Scalar ranking loss value
        """
        batch_size = predictions.size(0)
        if batch_size < 2:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)

        target_diff = targets.unsqueeze(1) - targets.unsqueeze(0)

        s_ij = torch.sign(target_diff)

        valid_mask = (s_ij != 0).float()

        pair_loss = torch.clamp(margin - s_ij * pred_diff, min=0.0)

        # Average over all valid pairs
        num_valid_pairs = valid_mask.sum()
        if num_valid_pairs == 0:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        loss = (pair_loss * valid_mask).sum() / num_valid_pairs
        return loss

    def _compute_loss(
        self,
        predictions: torch.Tensor,
        scores: torch.Tensor,
        loss_fn: nn.Module
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total loss according to configured loss type

        Args:
            predictions: Model predictions 
            scores: Ground truth scores 
            loss_fn: Base loss function (MSE/L1/Huber)

        Returns:
            (total_loss, loss_components) 
        """
        loss_components = {}

        if self.loss_type == 'mse_ranking':
            # Regression loss 
            reg_loss = loss_fn(predictions, scores)
            # Ranking loss 
            rank_loss = self.pairwise_ranking_loss(
                predictions, scores, margin=self.ranking_margin
            )
            # Combined: L_total = MSE + lambda * L_rank
            total_loss = reg_loss + self.ranking_weight * rank_loss

            loss_components['mse'] = reg_loss.item()
            loss_components['ranking'] = rank_loss.item()
            loss_components['total'] = total_loss.item()
        else:
            # Standard regression loss 
            total_loss = loss_fn(predictions, scores)
            loss_components['total'] = total_loss.item()

        return total_loss, loss_components
    
    def _train_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        loss_fn: nn.Module,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None
    ) -> Dict[str, float]:
        """
        Train one epoch 
        
        Args:
            model: Model 
            train_loader: Training data loader 
            optimizer: Optimizer 
            loss_fn: Loss function 
            scheduler: LR scheduler 
        
        Returns:
            Training metrics 
        """
        model.train()
        
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        for batch in pbar:
            # Move to device
            scores = batch['score'].to(self.device)
            
            # Forward pass
            h_text = batch.get('h_text', None)
            h_vis = batch.get('h_vis', None)
            h_logic = batch.get('h_logic', None)
            h_meta = batch.get('h_meta', None)
            
            if h_text is not None:
                h_text = h_text.to(self.device)
            if h_vis is not None:
                h_vis = h_vis.to(self.device)
            if h_logic is not None:
                h_logic = h_logic.to(self.device)
            if h_meta is not None:
                h_meta = h_meta.to(self.device)
            
            predictions = model(h_text, h_vis, h_logic, h_meta).squeeze(-1)

            # Compute loss
            loss, loss_components = self._compute_loss(predictions, scores, loss_fn)

            # Backward pass 
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping 
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)

            optimizer.step()

            # LR scheduler 
            if scheduler is not None and self.scheduler_type == 'onecycle':
                scheduler.step()

            # Record 
            total_loss += loss.item()
            all_preds.extend(predictions.detach().cpu().numpy())
            all_targets.extend(scores.detach().cpu().numpy())

            # Update progress bar with loss components 
            if self.loss_type == 'mse_ranking':
                pbar.set_postfix({
                    'mse': f'{loss_components["mse"]:.4f}',
                    'rank': f'{loss_components["ranking"]:.4f}',
                    'total': f'{loss_components["total"]:.4f}'
                })
            else:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Compute metrics 
        avg_loss = total_loss / len(train_loader)
        metrics = compute_metrics(np.array(all_preds), np.array(all_targets), self.metric_names)
        metrics['loss'] = avg_loss
        
        return metrics
    
    def _validate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        loss_fn: nn.Module
    ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str]]:
        """
        Validate 
        
        Args:
            model: Model 
            val_loader: Validation data loader 
            loss_fn: Loss function 
        
        Returns:
            (metrics, predictions, targets, ids) 
        """
        model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_ids = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validating', leave=False):
                scores = batch['score'].to(self.device)
                
                h_text = batch.get('h_text', None)
                h_vis = batch.get('h_vis', None)
                h_logic = batch.get('h_logic', None)
                h_meta = batch.get('h_meta', None)
                
                if h_text is not None:
                    h_text = h_text.to(self.device)
                if h_vis is not None:
                    h_vis = h_vis.to(self.device)
                if h_logic is not None:
                    h_logic = h_logic.to(self.device)
                if h_meta is not None:
                    h_meta = h_meta.to(self.device)
                
                predictions = model(h_text, h_vis, h_logic, h_meta).squeeze(-1)
                loss, _ = self._compute_loss(predictions, scores, loss_fn)
                
                total_loss += loss.item()
                all_preds.extend(predictions.cpu().numpy())
                all_targets.extend(scores.cpu().numpy())
                all_ids.extend(batch['paper_id'])
        
        # Compute metrics 
        avg_loss = total_loss / len(val_loader)
        metrics = compute_metrics(np.array(all_preds), np.array(all_targets), self.metric_names)
        metrics['loss'] = avg_loss
        
        return metrics, np.array(all_preds), np.array(all_targets), all_ids
    
    def train_fold(
        self,
        dataset: MultimodalDataset,
        train_idx: List[int],
        val_idx: List[int],
        fold: int = 0
    ) -> Tuple[Dict, np.ndarray, np.ndarray, List[str]]:
        """
        Train a single fold
        
        Args:
            dataset: Full dataset 
            train_idx: Training set indices 
            val_idx: Validation set indices 
            fold: Fold number 
        
        Returns:
            (best_metrics, predictions, targets, sample_ids) 
        """
        # Create data loaders 
        train_dataset = Subset(dataset, train_idx)
        val_dataset = Subset(dataset, val_idx)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        # Create model 
        model = MMHQAModel(self.config)
        model.to(self.device)
        
        # Optimizer 
        optimizer = self._get_optimizer(model)
        
        # LR scheduler 
        steps_per_epoch = len(train_loader)
        scheduler = self._get_scheduler(optimizer, steps_per_epoch)
        
        # Loss function 
        loss_fn = self._get_loss_fn()
        
        # Early stopping 
        best_score = -float('inf') if 'pearson' in self.monitor else float('inf')
        best_epoch = 0
        best_preds = None
        best_targets = None
        best_ids = None
        patience_counter = 0
        
        # Training loop 
        fold_dir = self.output_dir / f'fold_{fold}'
        fold_dir.mkdir(exist_ok=True, parents=True)
        
        for epoch in range(1, self.epochs + 1):
            # Train 
            train_metrics = self._train_epoch(
                model, train_loader, optimizer, loss_fn, scheduler
            )
            
            # Validate 
            val_metrics, val_preds, val_targets, val_ids = self._validate(
                model, val_loader, loss_fn
            )
            
            # LR scheduler 
            if scheduler is not None and self.scheduler_type == 'reducelronplateau':
                scheduler.step(val_metrics[self.monitor])
            elif scheduler is not None and self.scheduler_type == 'steplr':
                scheduler.step()
            
            # Record 
            current_score = val_metrics[self.monitor]
            
            is_better = False
            if 'pearson' in self.monitor or 'spearman' in self.monitor:
                if current_score > best_score + self.min_delta:
                    is_better = True
            else:
                if current_score < best_score - self.min_delta:
                    is_better = True
            
            if is_better:
                best_score = current_score
                best_epoch = epoch
                best_preds = val_preds
                best_targets = val_targets
                best_ids = val_ids
                patience_counter = 0
                
                # Save best model 
                torch.save(model.state_dict(), fold_dir / 'best_model.pt')
            else:
                patience_counter += 1
            
            if epoch % 10 == 0 or epoch == 1 or is_better:
                logger.info(f"Fold {fold}, Epoch {epoch}/{self.epochs}")
                logger.info(f"  Train loss: {train_metrics['loss']:.4f}")
                logger.info(f"  Val loss: {val_metrics['loss']:.4f}, "
                           f"Val {self.monitor}: {current_score:.4f} "
                           f"(best: {best_score:.4f} @ epoch {best_epoch})")
            
            # Early stopping 
            if self.use_early_stopping and patience_counter >= self.patience:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Save final model
        torch.save(model.state_dict(), fold_dir / 'last_model.pt')
        
        # Load best model
        model.load_state_dict(torch.load(fold_dir / 'best_model.pt'))
        
        # Final validation
        final_metrics, final_preds, final_targets, final_ids = self._validate(
            model, val_loader, loss_fn
        )
        
        logger.info(f"Fold {fold} complete, best {self.monitor}: {best_score:.4f}")
        
        return final_metrics, final_preds, final_targets, final_ids
    
    def train(self, dataset: MultimodalDataset) -> Dict:
        """
        Complete training pipeline
        
        Args:
            dataset: Full dataset
        
        Returns:
            Training results dictionary
        """
        logger.info("=" * 60)
        logger.info("Starting training")
        logger.info(f"Dataset size: {len(dataset)}")
        logger.info(f"Enabled modalities: {self.model.get_enabled_modalities()}")
        logger.info("=" * 60)
        
        # Get all scores 
        all_scores = dataset.get_all_scores()
        all_ids = dataset.get_all_ids()
        
        # Data splitting
        splits = split_data(
            all_scores,
            all_ids,
            method=self.validation_strategy,
            n_splits=self.n_splits,
            test_size=self.test_size,
            random_state=self.random_state
        )
        
        # Train each fold 
        all_preds = []
        all_targets = []
        all_ids_list = []
        fold_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(splits):
            logger.info(f"\n{'='*60}")
            logger.info(f"Fold {fold + 1}/{len(splits)}")
            logger.info(f"Train set: {len(train_idx)}, Val set: {len(val_idx)}")
            logger.info(f"{'='*60}")
            
            metrics, preds, targets, ids = self.train_fold(
                dataset, train_idx.tolist(), val_idx.tolist(), fold
            )
            
            fold_metrics.append(metrics)
            all_preds.extend(preds)
            all_targets.extend(targets)
            all_ids_list.extend(ids)
            
            logger.info(f"Fold {fold} metrics:")
            print_metrics(metrics, prefix='  ')
        
        # Overall metrics
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        overall_metrics = compute_metrics(all_preds, all_targets, self.metric_names)
        
        logger.info(f"\n{'='*60}")
        logger.info("Training success!")
        logger.info(f"Overall metrics:")
        print_metrics(overall_metrics, prefix='  ')
        
        # Average across folds 
        avg_metrics = {}
        for key in self.metric_names + ['loss']:
            if key in fold_metrics[0]:
                avg_metrics[key] = np.mean([m[key] for m in fold_metrics])
                avg_metrics[f'{key}_std'] = np.std([m[key] for m in fold_metrics])
        
        logger.info(f"\nAverage metrics across folds :")
        print_metrics(avg_metrics, prefix='  ')
        logger.info(f"{'='*60}")
        
        # Save results
        results = {
            'overall_metrics': overall_metrics,
            'fold_metrics': fold_metrics,
            'avg_metrics': avg_metrics,
            'predictions': all_preds,
            'targets': all_targets,
            'ids': all_ids_list
        }
        
        # Save predictions
        np.savez(
            self.output_dir / 'predictions.npz',
            predictions=all_preds,
            targets=all_targets,
            ids=np.array(all_ids_list)
        )
        
        return results
    
    def evaluate(
        self,
        dataset: MultimodalDataset,
        model_path: Optional[str] = None
    ) -> Dict:
        """
        Evaluate model
        
        Args:
            dataset: Evaluation dataset 
            model_path: Model path
        
        Returns:
            Evaluation metrics 
        """
        if model_path is not None:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.eval()
        
        data_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        loss_fn = self._get_loss_fn()
        metrics, preds, targets, ids = self._validate(self.model, data_loader, loss_fn)
        
        logger.info("Evaluation complete ")
        print_metrics(metrics, prefix='  ')
        
        return {
            'metrics': metrics,
            'predictions': preds,
            'targets': targets,
            'ids': ids
        }
    
    def predict(
        self,
        sample: Dict[str, torch.Tensor],
        model_path: Optional[str] = None
    ) -> float:
        """
        Predict single sample 
        
        Args:
            sample: Sample dictionary with modality features 
            model_path: Model path
        
        Returns:
            Predicted score
        """
        if model_path is not None:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.eval()
        
        with torch.no_grad():
            h_text = sample.get('h_text', None)
            h_vis = sample.get('h_vis', None)
            h_logic = sample.get('h_logic', None)
            h_meta = sample.get('h_meta', None)
            
            if h_text is not None:
                h_text = h_text.unsqueeze(0).to(self.device)
            if h_vis is not None:
                h_vis = h_vis.unsqueeze(0).to(self.device)
            if h_logic is not None:
                h_logic = h_logic.unsqueeze(0).to(self.device)
            if h_meta is not None:
                h_meta = h_meta.unsqueeze(0).to(self.device)
            
            prediction = self.model(h_text, h_vis, h_logic, h_meta).squeeze().item()
        
        return prediction
