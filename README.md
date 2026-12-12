# Simplifying Knowledge Transfer in Pretrained Models (TMLR 2025)
Official PyTorch implementation | [Paper](https://openreview.net/pdf?id=eQ9AVtDaP3)

## Abstract

> Pretrained models are ubiquitous in the current deep learning landscape, offering strong
results on a broad range of tasks. Recent works have shown that models differing in various 
design choices exhibit categorically diverse generalization behavior, resulting in one
model grasping distinct data-specific insights unavailable to the other. In this paper, we
propose to leverage large publicly available model repositories as an auxiliary source of
model improvements. We introduce a data partitioning strategy where pretrained models
autonomously adopt either the role of a student, seeking knowledge, or that of a teacher,
imparting knowledge. Experiments across various tasks demonstrate the effectiveness of
our proposed approach. In image classification, we improved the performance of ViT-B
by approximately 1.4% through bidirectional knowledge transfer with ViT-T. For semantic
segmentation, our method boosted all evaluation metrics by enabling knowledge transfer
both within and across backbone architectures. In video saliency prediction, our approach
achieved a new state-of-the-art. We further extend our approach to knowledge transfer
between multiple models, leading to considerable performance improvements for all model
participants.

## Setup
### Option A — Conda (recommended for reproducibility)

Create and activate the environment (name: `bi-kd`):

```bash
conda env create -f environment.yaml
conda activate bi-kd
```

### Optiona B - pip

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

NOTE: Refer to this [repo](https://github.com/NVlabs/MambaVision) for setting up environment for MambaVision-T2

## Usage
Add new models to model.py before using them.

### Image Classification
The experiments for Bi-KD can be run using:

```bash
bash scripts/train_bi_kd.sh --student_name STUDENT --teacher_name TEACHER
```

### CIFAR-10 noise/filter experiment

The downloader follows the archive URL and binary record format used by the [TensorFlow Datasets CIFAR builder](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/image_classification/cifar.py). It verifies the archive SHA-256 and extracts the five training batches and test batch under `<data-root>/cifar-10-batches-bin/`; TensorFlow itself is not required. The test split is evaluated only after model selection; a deterministic 10% split of the training data is used for validation. Noisy conditions apply seeded, symmetric 20% class-flip noise to training labels only.

Run the four seed-42 conditions first:

```bash
bash scripts/download_cifar10_tfds_source.sh
bash scripts/run_cifar10_bi_kd_matrix.sh stage1 --no_epochs 20 --batch_size 8
```

Review each run's `metrics.csv` before explicitly starting seeds 43 and 44:

```bash
STAGE1_VERIFIED=1 bash scripts/run_cifar10_bi_kd_matrix.sh stage2 --no_epochs 20 --batch_size 8
```

The runner uses an ImageNet-pretrained ViT-Tiny teacher and ResNet18 student. It writes epoch metrics and final test accuracy under `runs/cifar10_bi_kd/<condition>_seed<seed>/metrics.csv`; Stage 2 also writes `summary.csv` with sample mean and standard deviation across the three seeds. Set `PYTHON_BIN` if the active environment's Python executable is not on `PATH`.

The experiments for transferring knowledge between 3 models can be run using:

```bash
bash scripts/train_tri_kd.sh --model_1 MODEL_1 --model_2 MODEL_2 --model_3 MODEL_3
```

The experiments for transferring knowledge between 4 models can be run using:

```bash
bash scripts/train_quad_kd.sh --model_1 MODEL_1 --model_2 MODEL_2 --model_3 MODEL_3 --model_$ MODEL_4
```

For transferring knowledge between ViT models, refer to this [fork](https://github.com/Syd-J/pytorch-image-models) of this [repo](https://github.com/huggingface/pytorch-image-models)

### Semantic Segmentation
For running experiments on semantic segmentation, refer to this [fork](https://github.com/Syd-J/Mask2Former) of this [repo](https://github.com/facebookresearch/Mask2Former)

### Video Saliency Prediction
The experiments for Bi-KD on video saliency prediction can be run using:

```bash
bash scripts/train_sal_bi_kd.sh DHF1K        # for experiments on DHF1K
bash scripts/train_sal_bi_kd.sh Hollywood2   # for experiments on Hollywood2
```

The experiments for transferring knowledge between 3 models can be run using:

```bash
bash scripts/train_sal_tri_kd.sh DHF1K        # for experiments on DHF1K
bash scripts/train_sal_tri_kd.sh Hollywood2   # for experiments on Hollywood2
```

NOTE: Refer to this [repo](https://github.com/ViNet-Saliency/vinet_v2) for evaluating ViNet-A & ViNet-S, and to this [repo](https://github.com/wusonghe/TMFI-Net) for evaluating TMFI-Net

## Models
Checkpoints for MAE and video saliency models can be found [here](https://iiithydresearch-my.sharepoint.com/:f:/g/personal/siddharth_jain_research_iiit_ac_in/EvP913lpZNRCqM7Prp4huYwBJQSc0gRqz9Knz-Y13qoqbw?e=V21u7A), move them to src/pretrained

## Citation

If your find this project useful in your research, please consider citing:

```bibtex
@article{
jain2025simplifying,
title={Simplifying Knowledge Transfer in Pretrained Models},
author={Siddharth Jain and Shyamgopal Karthik and Vineet Gandhi},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2025},
url={https://openreview.net/pdf?id=eQ9AVtDaP3},
}
```

## Seed 42 CIFAR-10 Test Matrix

| Condition | Noise | Top-1 Gate | ResNet-18 Test | ViT-Tiny Test |
|---|---:|:---:|---:|---:|
| Clean + Standard | 0% | No | 95.88% | 97.31% |
| Clean + Filtered | 0% | Yes | 95.59% | 97.33% |
| 20% Noise + Standard | 20% | No | 94.36% | 96.22% |
| 20% Noise + Filtered | 20% | Yes | 94.29% | 95.92% |

> **Best-val checkpoint test accuracy (CIFAR-10, Seed 42).** Top-1 gating yields +0.02% / -0.30% on ViT-Tiny — null test gain despite aggressive noisy-sample rejection.

```mermaid
flowchart LR
    X["Corrupted image<br/>true label: Cat<br/>observed label: Dog"]

    subgraph Standard["Standard Bi-KD"]
        S1["Teacher predicts Cat<br/>91% of time"]
        S2["Cat prediction differs<br/>from observed label Dog"]
        S3["Distillation stays ON"]
        S4["Student receives soft<br/>Cat probabilities"]
        S5["Student is buffered against<br/>CE(pred, Dog)"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph Filtered["Top-1 Filtered Bi-KD"]
        F1["Teacher predicts Cat"]
        F2["Cat prediction differs<br/>from observed label Dog"]
        F3["Top-1 gate = 0"]
        F4["Distillation coefficient is zero"]
        F5["Student receives only<br/>CE(pred, Dog)"]
        F6["Faster memorization of<br/>the wrong Dog label"]
        F1 --> F2 --> F3 --> F4 --> F5 --> F6
    end

    X --> S1
    X --> F1
```

## Top-1 Agreement Gate

```python
# Keep distillation for an image only when the ViT-Tiny teacher agrees
# with the observed training label at top-1.
gate = (vit_logits.argmax(dim=1) == observed_labels).float()
applied_gate = gate if filtered else torch.ones_like(gate)

distill_loss = (applied_gate * distill_per_sample).mean()
```

> **Log audit**
>
> - **20 unique epochs/CSV**
> - **Fixed AdamW:** Teacher `1e-5`, Student `1e-4`
> - **No LR scheduler**
> - **Final test:** separate `best_val` ViT-Tiny and ResNet-18 checkpoints are reloaded before untouched CIFAR-10 test evaluation.
