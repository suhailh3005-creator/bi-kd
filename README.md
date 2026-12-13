# Bi-KD: CIFAR-10 Noise and Filtering Results

This repository implements bidirectional knowledge distillation across pretrained models. The table and plot below summarize the completed Seed 42 CIFAR-10 experiment: clean versus 20% noisy labels, with standard versus Top-1-filtered distillation.

## Seed 42 Test Results

| Condition | Noise | Top-1 Gate | ResNet-18 Test | ViT-Tiny Test |
|---|---:|:---:|---:|---:|
| Clean + Standard | 0% | No | 95.88% | 97.31% |
| Clean + Filtered | 0% | Yes | 95.59% | 97.33% |
| 20% Noise + Standard | 20% | No | 94.36% | 96.22% |
| 20% Noise + Filtered | 20% | Yes | 94.29% | 95.92% |

**Result:** Top-1 gating changed ViT-Tiny test accuracy by **+0.02 percentage points** on clean data and **-0.30 points** under 20% label noise. For ResNet-18, the changes were **-0.29** and **-0.07 points**, respectively. The noisy filtered condition sharply reduced noisy-sample retention, but did not improve test accuracy in this seed.

## Continuous Noisy-Run Dynamics

The plot compares the uninterrupted portion of each run: Noisy + Standard through Epoch 12 and Noisy + Filtered through Epoch 19. Filtered epochs 20 and resumed Standard epochs are intentionally excluded from this dynamics comparison.

![Seed 42 noisy CIFAR-10 validation accuracy and noisy-sample retention across epochs](runs/cifar10_bi_kd/seed42_noisy_dynamics_epochs1-12_vs_epochs1-19.png)

[Open the plot as PDF](runs/cifar10_bi_kd/seed42_noisy_dynamics_epochs1-12_vs_epochs1-19.pdf)

## Audit Notes

- **Run:** CIFAR-10, Seed 42; all four conditions have 20 unique epoch rows and one final-test row in their CSV.
- **Optimizer:** Fixed AdamW learning rates: ViT-Tiny teacher `1e-5`, ResNet-18 student `1e-4`. No learning-rate scheduler or warm restarts were used.
- **Checkpoint selection:** The final test evaluation reloads each model's best-validation checkpoint; it does not necessarily evaluate Epoch 20 weights.
- **Validation/test separation:** A deterministic 10% holdout from CIFAR-10 training data is used for validation. The official 10,000-image test split is evaluated after model selection.
- **Noise:** Seeded 20% symmetric class-flip noise is applied only to training labels; original labels are retained for noisy-sample diagnostics.
- **Per-epoch CSVs:** `runs/cifar10_bi_kd/<condition>_seed42/metrics.csv` includes validation accuracy, teacher share, clean/noisy gate retention, noisy teacher accuracy against clean and observed labels, and final test accuracy.

## Filtering Rule

For each training example, the gate is enabled when the ViT-Tiny teacher's top-1 class agrees with the observed training label:

```python
gate = (vit_logits.argmax(dim=1) == observed_labels).float()
applied_gate = gate if filtered else torch.ones_like(gate)
distill_loss = (applied_gate * distill_per_sample).mean()
```

On a corrupted Cat image labeled Dog, a teacher prediction of Cat disagrees with the observed label. Standard Bi-KD still applies distillation; Top-1 filtering sets the distillation gate to zero, leaving the student's cross-entropy against Dog active.

```mermaid
flowchart LR
    X["Corrupted image<br/>true label: Cat<br/>observed label: Dog"]
    subgraph Standard["Standard Bi-KD"]
        S1["Teacher predicts Cat"] --> S2["Disagrees with Dog"] --> S3["Distillation stays on"] --> S4["Student receives soft Cat probabilities"]
    end
    subgraph Filtered["Top-1 Filtered Bi-KD"]
        F1["Teacher predicts Cat"] --> F2["Disagrees with Dog"] --> F3["Gate = 0"] --> F4["Student learns from CE(pred, Dog) only"]
    end
    X --> S1
    X --> F1
```

## Reproduce the CIFAR-10 Matrix

The downloader uses the CIFAR-10 binary archive and record format referenced by the [TensorFlow Datasets CIFAR builder](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/image_classification/cifar.py). TensorFlow is not required. Data is extracted under `data/cifar-10-batches-bin/`.

Run the four Seed 42 conditions first, then inspect each run's CSV before launching later seeds:

```bash
bash scripts/download_cifar10_tfds_source.sh
PYTHON_BIN=/path/to/python bash scripts/run_cifar10_bi_kd_matrix.sh stage1 --no_epochs 20 --batch_size 32
STAGE1_VERIFIED=1 PYTHON_BIN=/path/to/python bash scripts/run_cifar10_bi_kd_matrix.sh stage2 --no_epochs 20 --batch_size 32
```

The runner uses an ImageNet-pretrained ViT-Tiny teacher and ResNet-18 student. Stage 2 runs Seeds 43 and 44 and writes a three-seed summary. Set `DATA_ROOT` or `OUTPUT_DIR` to override defaults.

## Repository

This is the official implementation of [Simplifying Knowledge Transfer in Pretrained Models](https://openreview.net/pdf?id=eQ9AVtDaP3), published in TMLR 2025. The paper's method lets pretrained models dynamically take teacher and student roles during bidirectional knowledge transfer.

### Setup

```bash
conda env create -f environment.yml
conda activate bi-kd
```

Alternatively, install Python dependencies with `pip install -r requirements.txt`. Some optional models have additional setup requirements; see the [MambaVision repository](https://github.com/NVlabs/MambaVision).

### Other experiment entry points

- Image classification: `bash scripts/train_bi_kd.sh --student_name STUDENT --teacher_name TEACHER`
- Three-model transfer: `bash scripts/train_tri_kd.sh --model_1 MODEL_1 --model_2 MODEL_2 --model_3 MODEL_3`
- Four-model transfer: `bash scripts/train_quad_kd.sh --model_1 MODEL_1 --model_2 MODEL_2 --model_3 MODEL_3 --model_4 MODEL_4`
- Video saliency: `bash scripts/train_sal_bi_kd.sh DHF1K` or `Hollywood2`
- Three-model video saliency: `bash scripts/train_sal_tri_kd.sh DHF1K` or `Hollywood2`

For ViT transfer experiments, see the [pytorch-image-models fork](https://github.com/Syd-J/pytorch-image-models). For semantic segmentation, see the [Mask2Former fork](https://github.com/Syd-J/Mask2Former). Video saliency evaluation references: [ViNet](https://github.com/ViNet-Saliency/vinet_v2) and [TMFI-Net](https://github.com/wusonghe/TMFI-Net).

### Citation

```bibtex
@article{jain2025simplifying,
  title={Simplifying Knowledge Transfer in Pretrained Models},
  author={Siddharth Jain and Shyamgopal Karthik and Vineet Gandhi},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2025},
  url={https://openreview.net/forum?id=eQ9AVtDaP3}
}
```
