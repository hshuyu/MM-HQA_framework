# MM-HQA: Multi-Modal Human-like Thesis Quality Assessment

A Multi-Modal Framework for Human-like Thesis Quality Assessment

### Introduction

MM-HQA is a multi-modal framework for graduate thesis quality assessment. It integrates information from four modalities — textual semantics, visual figures, logical reasoning, and academic context — to achieve automated quality scoring prediction for graduate theses.

### Architecture Overview

The MM-HQA framework consists of four modality streams and one fusion module.

#### Four Modality Streams

1. **HSS (Hierarchical Semantic Stream)**
   - Input: Paper title, abstract, body paragraphs, conclusion
   - Processing: Key paragraph selection → Sentence-BERT → Longformer
   - Output: 768-dim textual semantic features

2. **VPAS (Visual Perception & Alignment Stream)**
   - Input: Scientific figures in the paper
   - Processing: CLIP image-text encoding → Dual-weight mechanism (α+β) → Adaptive aggregation
   - Output: 768-dim visual features

3. **LRES (Logic Reasoning Enhancement Stream)**
   - Input: Paper text
   - Processing: Large Language Model (LLM) → 7-dimensional scoring (innovation, logic, methodology completeness, etc.)
   - Output: 7-dim raw scores or projected 32/64-dim features

4. **ACS (Academic Context Stream)**
   - Input: Metadata such as institution, supervisor, discipline
   - Processing: Sinusoidal positional encoding + Fixed random embedding
   - Output: 512-dim metadata features

#### Fusion Module

- **Cross-Modal Attention**: Cross-modal attention interaction between textual and visual modalities
- **Feature Concatenation**: Concatenate all modality features
- **Fusion Head**: 3-layer MLP mapping to final prediction score

### Directory Structure

```
MM-HQA/
├── README.md                    # Project documentation
├── requirements.txt             # Dependencies
├── configs/
│   └── config.yaml              # Configuration file
├── mm_hqa/                      # Core code
│   ├── __init__.py
│   ├── model.py                 # Complete MM-HQA model
│   ├── trainer.py               # Trainer
│   ├── streams/                 # Four modality streams
│   │   ├── __init__.py
│   │   ├── hss_stream.py        # Hierarchical Semantic Stream
│   │   ├── vpas_stream.py       # Visual Perception & Alignment Stream
│   │   ├── lres_stream.py       # Logic Reasoning Enhancement Stream
│   │   └── acs_stream.py        # Academic Context Stream
│   ├── fusion/                  # Fusion module
│   │   ├── __init__.py
│   │   ├── cross_modal_attention.py  # Cross-Modal Attention
│   │   └── fusion_head.py       # Fusion Head (MLP)
│   ├── data/                    # Data module
│   │   ├── __init__.py
│   │   ├── dataset.py           # Multi-modal dataset
│   │   └── data_utils.py        # Data utility functions
│   └── utils/                   # Utility module
│       ├── __init__.py
│       ├── config.py            # Configuration loader
│       └── metrics.py           # Evaluation metrics
├── scripts/                     # Scripts
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation script
│   └── predict.py               # Prediction script
└── experiments/                 # Experiment scripts
    ├── ablation_study.py        # Ablation study
    └── hyperparameter_search.py # Hyperparameter search
```

### Installation

#### Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA 11.0+ (recommended for GPU acceleration)

#### Installation Steps

1. Clone the repository:
```bash
git clone https://github.com/your-username/MM-HQA.git
cd MM-HQA
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download pre-trained models (optional, for feature extraction):
   - Sentence-BERT: `sentence-transformers/all-MiniLM-L6-v2`
   - Longformer: `allenai/longformer-base-4096`
   - CLIP: `openai/clip-vit-base-patch32`

### Usage

#### 1. Feature Extraction

First, extract features from the four modalities and save them as npy files.

```python
from mm_hqa.streams import HSSStream, VPASStream, LRESStream, ACSStream

# Text features
hss = HSSStream(config)
h_text = hss.process_file('paper.md')

# Visual features
vpas = VPASStream(config)
h_vis = vpas.process_file('paper.md', title, abstract, keywords)

# Logic features
lres = LRESStream(config)
h_logic = lres.process_single(title, abstract, keywords, institution)

# Metadata features
acs = ACSStream(config)
acs.fit(meta_data_df)
h_meta = acs.encode_single(row)
```

#### 2. Train the Model

Train the model using pre-extracted features:

```bash
python scripts/train.py \
    --config configs/config.yaml \
    --feature_dir ./data/features \
    --score_file ./data/scores.xlsx \
    --output_dir ./outputs \
    --device cuda
```

#### 3. Evaluate the Model

```bash
python scripts/evaluate.py \
    --config configs/config.yaml \
    --feature_dir ./data/features \
    --score_file ./data/test_scores.xlsx \
    --model_path ./outputs/fold_0/best_model.pt \
    --output_dir ./eval_outputs
```

#### 4. Single Paper Prediction

```bash
python scripts/predict.py \
    --config configs/config.yaml \
    --model_path ./outputs/fold_0/best_model.pt \
    --text_feature ./data/features/paper1_htext.npy \
    --vis_feature ./data/features/paper1_hvis.npy \
    --logic_feature ./data/features/paper1_hlogic.npy \
    --meta_feature ./data/features/paper1_hmeta.npy
```

### Experiments

#### Ablation Study

Test the impact of different modality combinations on performance:

```bash
python experiments/ablation_study.py \
    --config configs/config.yaml \
    --feature_dir ./data/features \
    --score_file ./data/scores.xlsx \
    --output_dir ./ablation_outputs
```

Run only single modality experiments:

```bash
python experiments/ablation_study.py \
    --config configs/config.yaml \
    --feature_dir ./data/features \
    --score_file ./data/scores.xlsx \
    --output_dir ./ablation_outputs \
    --single_modalities
```

#### Hyperparameter Search

Grid search for optimal hyperparameter combinations:

```bash
python experiments/hyperparameter_search.py \
    --config configs/config.yaml \
    --feature_dir ./data/features \
    --score_file ./data/scores.xlsx \
    --output_dir ./hp_search_outputs
```

Quick search (smaller search space):

```bash
python experiments/hyperparameter_search.py \
    --config configs/config.yaml \
    --feature_dir ./data/features \
    --score_file ./data/scores.xlsx \
    --output_dir ./hp_search_outputs \
    --quick
```

### Configuration

Main configuration items (`configs/config.yaml`):

#### Modality Dimensions

```yaml
modalities:
  text_dim: 768      # Text feature dimension
  vis_dim: 768       # Visual feature dimension
  logic_dim: 32      # Logic feature dimension (after projection)
  meta_dim: 512      # Metadata feature dimension
```

#### Fusion Module

```yaml
fusion:
  use_cross_attention: true    # Whether to use cross-modal attention
  cross_attention:
    num_heads: 8               # Number of attention heads
    dropout: 0.1               # Dropout rate
  head:
    hidden_dims: [512, 128]    # Hidden layer dimensions
    dropout: 0.2               # Dropout rate
```

#### Training Configuration

```yaml
training:
  epochs: 100                  # Number of training epochs
  batch_size: 32               # Batch size
  learning_rate: 0.001         # Learning rate
  weight_decay: 0.0001         # Weight decay
  grad_clip: 5.0               # Gradient clipping
  
  # Validation strategy: kfold / holdout / stratified
  validation_strategy: kfold
  n_splits: 5                  # Number of K folds
  
  # Optimizer: adam / adamw / sgd
  optimizer: adamw
  
  # Learning rate scheduler: none / onecycle / reducelronplateau / steplr
  scheduler: onecycle
  
  # Loss function: mse / l1 / huber
  loss: mse
  
  # Early stopping
  early_stopping:
    enabled: true
    patience: 15
    min_delta: 0.0001
    monitor: val_pearson
```

#### Ablation Study

```yaml
ablation:
  use_text: true
  use_vis: true
  use_logic: true
  use_meta: true
```

### Evaluation Metrics

Supported evaluation metrics:

- **Mean Absolute Error** (`mae`): Mean Absolute Error
- **Root Mean Squared Error** (`rmse`): Root Mean Squared Error
- **Pearson Correlation Coefficient** (`pearson`): Linear correlation between predictions and ground truth
- **Spearman Correlation Coefficient** (`spearman`): Rank correlation between predictions and ground truth
- **R-squared** (`r2`): Coefficient of determination
