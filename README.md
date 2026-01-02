# MAC-ReID: MLLM-Augmented Cross-Modal Attribute-Consistent Person Re-Identification

<p align="center">
  <img src="figures/fig_teaser.png" alt="MAC-ReID Teaser" width="80%">
</p>

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 1.10+](https://img.shields.io/badge/pytorch-1.10+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Overview

**MAC-ReID** is a framework for text-based person re-identification that leverages Multimodal Large Language Models (MLLMs) for data augmentation and introduces Part-Guided Alignment (PGA) for fine-grained cross-modal matching.

### Key Features

- 🔄 **MLLM-Augmented Data Generation**: Uses Qwen2.5-7B-Instruct for text paraphrasing and Qwen3-VL-8B-Instruct for vision-language caption generation
- 🎯 **Part-Guided Alignment (PGA)**: Extracts body-part features (head, torso, legs) for fine-grained identity supervision
- 🏷️ **Attribute-Consistent Learning**: Explicit attribute prediction heads with cross-modal consistency constraints
- 📈 **State-of-the-Art Performance**: Achieves 59.20% Rank-1 on RSTPReid (+1.45% over baseline)

## 🏗️ Architecture

<p align="center">
  <img src="figures/fig_pipeline_v2.png" alt="MAC-ReID Pipeline" width="100%">
</p>

The framework extends [IRRA](https://github.com/anosorae/IRRA) with three key innovations:

1. **MLLM-Augmented Training Data**: Diverse caption generation and structured attribute extraction
2. **Part-Guided Alignment**: Body-part-specific identity supervision for fine-grained matching
3. **Attribute-Consistent Learning**: Cross-modal attribute prediction with consistency regularization

## 📊 Results

### Main Results on RSTPReid

| Method           | Rank-1    | Rank-5    | Rank-10   | mAP       |
| ---------------- | --------- | --------- | --------- | --------- |
| IRRA (baseline)  | 57.75     | 80.35     | 87.65     | 45.05     |
| + Augmented Data | 59.10     | 80.90     | 88.50     | 47.20     |
| **+ PGA (Ours)** | **59.20** | **81.15** | **89.10** | **47.64** |

### Data Augmentation Example

<p align="center">
  <img src="figures/fig_augmentation_example.png" alt="Augmentation Example" width="80%">
</p>

## 🚀 Quick Start

### Requirements

```bash
pip install torch torchvision
pip install transformers
pip install ftfy regex tqdm
pip install yacs prettytable
```

### Dataset Preparation

1. Download [RSTPReid](https://github.com/NjtechCVLab/RSTPReid-Dataset) dataset
2. Place it in `data/RSTPReid/`
3. Run augmentation script (requires OpenRouter API key):

```bash
export OPENROUTER_API_KEY="your-api-key"
python src/generate_augmented_dataset.py --dataset_path data/RSTPReid
```

### Training

**Baseline IRRA:**
```bash
python src/train.py \
    --name baseline \
    --img_aug \
    --batch_size 64 \
    --MLM \
    --dataset_name RSTPReid \
    --num_epoch 10
```

**MAC-ReID with PGA:**
```bash
python src/train_mac_reid_phase12.py \
    --name mac_reid_pga \
    --img_aug \
    --batch_size 64 \
    --MLM \
    --dataset_name RSTPReid-Aug \
    --num_epoch 10 \
    --pga_weight 0.5 \
    --attr_weight 1.0
```

### Inference

```bash
python src/test.py \
    --config-file configs/RSTPReid.yaml \
    --checkpoint path/to/checkpoint.pth
```

## 📁 Project Structure

```
MAC-ReID/
├── src/
│   ├── model/                    # Model architectures
│   │   ├── mac_reid_phase12.py   # MAC-ReID with PGA
│   │   ├── objectives.py         # Loss functions
│   │   └── attribute_objectives.py
│   ├── irra_datasets/            # Dataset loaders
│   ├── solver/                   # Training utilities
│   ├── processor/                # Data processors
│   ├── utils/                    # Helper functions
│   ├── train_mac_reid_phase12.py # Main training script
│   └── generate_augmented_dataset.py
├── notebooks/                    # Training notebooks (Colab)
├── configs/                      # Configuration files
├── figures/                      # Paper figures
└── docs/                         # Documentation
```

## 📓 Notebooks

We provide Colab notebooks for easy training:

- `notebooks/train_baseline_irra.ipynb` - Train baseline IRRA model
- `notebooks/run_mac_reid_pga_only.ipynb` - Train MAC-ReID with PGA
- `notebooks/run_mac_reid_pga_soft_attr.ipynb` - Train with soft attribute loss

**Note:** All experiments are trained for 10 epochs due to Colab T4 GPU constraints (original IRRA uses 60 epochs).

## 🔧 Configuration

Key hyperparameters:

| Parameter     | Value    | Description           |
| ------------- | -------- | --------------------- |
| Backbone      | ViT-B/16 | CLIP pretrained       |
| Image Size    | 384×128  | Height × Width        |
| Batch Size    | 64       | Per GPU               |
| Learning Rate | 1e-5     | Adam optimizer        |
| Epochs        | 10       | Training epochs       |
| λ_PGA         | 0.5      | PGA loss weight       |
| λ_attr        | 1.0      | Attribute loss weight |

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@article{macreid2025,
  title={MAC-ReID: MLLM-Augmented Cross-Modal Attribute-Consistent Person Re-Identification},
  author={Ngo, Hoang Bach and Phan, Minh Quang and Le, Duc Phu},
  journal={Computer Vision Final Project},
  year={2025}
}
```

## 🙏 Acknowledgements

This work builds upon:
- [IRRA](https://github.com/anosorae/IRRA) - Baseline architecture
- [CLIP](https://github.com/openai/CLIP) - Vision-language backbone
- [Qwen](https://github.com/QwenLM/Qwen2.5) - LLM for data augmentation

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <img src="figures/fig_comparison.png" alt="Results Comparison" width="60%">
</p>
