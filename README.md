# Bi-KD: CIFAR-10 Noise and Filtering Results

This repository is an adaptation of [Syd-J/Bi-KD](https://github.com/Syd-J/Bi-KD), the official implementation of *Simplifying Knowledge Transfer in Pretrained Models*. It adds CIFAR-10 label-noise experiments and a Top-1 distillation gate. The results below cover Seed 42 only: clean versus 20% noisy labels, with standard versus Top-1-filtered distillation.

## Seed 42 Test Results

| Condition | Noise | Top-1 Gate | ResNet-18 Test | ViT-Tiny Test |
|---|---:|:---:|---:|---:|
| Clean + Standard | 0% | No | 95.88% | 97.31% |
| Clean + Filtered | 0% | Yes | 95.59% | 97.33% |
| 20% Noise + Standard | 20% | No | 94.36% | 96.22% |
| 20% Noise + Filtered | 20% | Yes | 94.29% | 95.92% |

**Result:** Top-1 gating changed ViT-Tiny test accuracy by **+0.02 percentage points** on clean data and **-0.30 points** under 20% label noise. For ResNet-18, the changes were **-0.29** and **-0.07 points**, respectively. Filtering did not improve test accuracy under noise in this seed.

**Caveat on the noisy rows:** both noisy runs were resumed from their best-validation checkpoints with a fresh optimizer, Standard at epoch 13 and Filtered at epoch 20. The ViT-Tiny test scores therefore do not compare like with like: the Standard checkpoint comes from epoch 13, after its resume, while the Filtered checkpoint comes from epoch 6, before its resume. Treat the -0.30 point difference as inconclusive.

**Noisy-sample retention:** filtering did not reduce the share of noisy samples passing the gate. At epoch 12, the last epoch before either run was resumed, it was 7.87% with filtering and 6.98% without. Retention logged after the resumes is not comparable between conditions.

## Uninterrupted Noisy-Run Dynamics

These plots come from a separate pair of Seed 42 runs on CIFAR-10 with 20% label noise, one ungated and one gated. Each logged 20 epochs without a resume. They report validation accuracy only; no test evaluation was run for them.

| Arm | Peak ViT-Tiny val (epoch) | Final ViT-Tiny val (epoch) | Noisy samples passing the gate, epoch 20 |
|---|---:|---:|---:|
| Ungated | 96.54% (7) | 91.20% (20) | 35.8% (measured, not applied) |
| Gated | 96.14% (6) | 90.28% (20) | 40.9% |

![ViT-Tiny validation accuracy per epoch, ungated versus gated](artifacts/plots/val_accuracy_per_epoch.png)

![Fraction of noisy samples with the gate active per epoch, ungated versus gated](artifacts/plots/noisy_retention_per_epoch.png)

PDF versions: [validation accuracy](artifacts/plots/val_accuracy_per_epoch.pdf), [noisy retention](artifacts/plots/noisy_retention_per_epoch.pdf). Plotted values: [plotted_epochs_summary.csv](artifacts/plots/plotted_epochs_summary.csv).

In this seed, gating did not improve ViT-Tiny validation accuracy. In both arms, validation accuracy fell after its peak while a growing share of noisy samples passed the gate, meaning ViT-Tiny increasingly predicted the corrupted label. One seed cannot establish a general effect.

## Audit Notes

- **Test-table runs:** CIFAR-10, Seed 42; all four conditions have 20 unique epoch rows and one final-test row in their CSV. The two noisy conditions include a resume, as described above.
- **Uninterrupted runs:** Produced by `scripts/run_distillation_audit.py`, which applies the same gate and loss as `src/train_bi_kd.py` and has no resume option.
- **Optimizer:** Fixed AdamW learning rates: ViT-Tiny teacher `1e-5`, ResNet-18 student `1e-4`. No learning-rate scheduler or warm restarts were used.
- **Checkpoint selection:** The final test evaluation reloads each model's best-validation checkpoint; it does not necessarily evaluate Epoch 20 weights.
- **Validation/test separation:** A deterministic 10% holdout from CIFAR-10 training data is used for validation. The official 10,000-image test split is evaluated after model selection.
- **Noise:** Seeded 20% symmetric class-flip noise is applied only to training labels; original labels are retained for noisy-sample diagnostics.
- **Batch size:** Both trainers default to 8. The logs do not record the batch size used.
- **Raw logs:** Everything under `runs/` is gitignored and not included in this repository. When generated locally, `runs/cifar10_bi_kd/<condition>_seed42/metrics.csv` includes validation accuracy, teacher share, clean/noisy gate retention, noisy teacher accuracy against clean and observed labels, and final test accuracy.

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
PYTHON_BIN=/path/to/python bash scripts/run_cifar10_bi_kd_matrix.sh stage1 --no_epochs 20
STAGE1_VERIFIED=1 PYTHON_BIN=/path/to/python bash scripts/run_cifar10_bi_kd_matrix.sh stage2 --no_epochs 20
```

These commands use the default batch size of 8. To change it, append `--batch_size N` to both; results may then differ from those above.

The runner uses an ImageNet-pretrained ViT-Tiny teacher and ResNet-18 student. Stage 2 runs Seeds 43 and 44 and writes a three-seed summary. Set `DATA_ROOT` or `OUTPUT_DIR` to override defaults.

To regenerate the uninterrupted runs and their plots, run from the repository root:

```bash
python scripts/run_distillation_audit.py --arm both --epochs 20 --seed 42
python scripts/plot_distillation_audit.py
```

The first command, including with `--smoke-test`, overwrites any existing `runs/seed42_ungated/metrics.csv` and `runs/seed42_gated/metrics.csv`. The second reads those files, so it needs the first to have completed.

## Repository

This is not the official implementation. It is an adaptation of [Syd-J/Bi-KD](https://github.com/Syd-J/Bi-KD), the authors' official code for [Simplifying Knowledge Transfer in Pretrained Models](https://openreview.net/pdf?id=eQ9AVtDaP3), published in TMLR 2025. The original method and base code are theirs; the CIFAR-10 label-noise experiments and Top-1 gate were added here. The paper's method lets pretrained models dynamically take teacher and student roles during bidirectional knowledge transfer.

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
