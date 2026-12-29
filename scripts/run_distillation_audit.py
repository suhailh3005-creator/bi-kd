import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


FIELDS = ["epoch", "train_loss", "val_acc", "noisy_retention", "gate_active_frac"]
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", choices=["ungated", "gated", "both"], default="both")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--noise-rate", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    return parser.parse_args()


class CIFAR10Binary:
    def __init__(self, data_root, train):
        binary_root = data_root / "cifar-10-batches-bin"
        names = [f"data_batch_{index}.bin" for index in range(1, 6)] if train else ["test_batch.bin"]
        batches = []
        for name in names:
            path = binary_root / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing CIFAR-10 binary data at {path}; pass --data-root pointing to its parent directory")
            records = np.fromfile(path, dtype=np.uint8)
            if records.size % 3073:
                raise ValueError(f"Invalid CIFAR-10 binary record length: {path}")
            batches.append(records.reshape(-1, 3073))
        records = np.concatenate(batches, axis=0)
        expected = 50000 if train else 10000
        if len(records) != expected:
            raise ValueError(f"Expected {expected} CIFAR-10 samples, found {len(records)}")
        self.targets = records[:, 0].astype(np.int64)
        if np.any(self.targets >= 10):
            raise ValueError("CIFAR-10 labels must be in the range 0 through 9")
        self.data = records[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    def __len__(self):
        return len(self.targets)


class CIFAR10View(Dataset):
    def __init__(self, base, indices, observed, noisy, training):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.observed = observed
        self.noisy = noisy
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]) if training else transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        image = self.transform(Image.fromarray(self.base.data[index]))
        clean = int(self.base.targets[index])
        observed = clean if self.observed is None else int(self.observed[index])
        noisy = False if self.noisy is None else bool(self.noisy[index])
        return image, observed, clean, noisy


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prepare_data(args):
    if not 0.0 <= args.noise_rate < 1.0:
        raise ValueError("--noise-rate must be in [0, 1)")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be in (0, 1)")
    base = CIFAR10Binary(args.data_root, train=True)
    clean_labels = base.targets
    split_rng = np.random.default_rng(args.seed)
    permutation = split_rng.permutation(len(base))
    val_count = int(round(len(base) * args.val_fraction))
    val_indices = permutation[:val_count]
    train_indices = permutation[val_count:]
    observed = clean_labels.copy()
    noisy = np.zeros(len(clean_labels), dtype=np.bool_)
    noise_count = int(round(len(train_indices) * args.noise_rate))
    noise_rng = np.random.default_rng(args.seed)
    selected = noise_rng.choice(train_indices, size=noise_count, replace=False)
    offsets = noise_rng.integers(1, 10, size=noise_count)
    observed[selected] = (observed[selected] + offsets) % 10
    noisy[selected] = True
    if np.intersect1d(train_indices, val_indices).size:
        raise RuntimeError("Training and validation indices overlap")
    return base, train_indices, val_indices, observed, noisy


def normalized(images, mean, std, device):
    images = images.to(device, non_blocking=True)
    means = images.new_tensor(mean).view(1, 3, 1, 1)
    stds = images.new_tensor(std).view(1, 3, 1, 1)
    return (images - means) / stds


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, _, clean, _ in loader:
            inputs = normalized(images, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), device)
            logits = model(inputs)
            correct += (logits.argmax(dim=1).cpu() == clean).sum().item()
            total += clean.numel()
    return 100.0 * correct / total


def run_arm(name, args, base, train_indices, val_indices, observed, noisy, epochs):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke_test:
        train_indices = train_indices[:512]
        val_indices = val_indices[:256]
    train_set = CIFAR10View(base, train_indices, observed, noisy, True)
    val_set = CIFAR10View(base, val_indices, None, None, False)
    generator = torch.Generator().manual_seed(args.seed)
    options = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **options)
    val_loader = DataLoader(val_set, shuffle=False, **options)
    vit = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=10).to(device)
    resnet = timm.create_model("resnet18", pretrained=True, num_classes=10).to(device)
    vit_optimizer = torch.optim.AdamW(vit.parameters(), lr=1e-5, weight_decay=1e-5)
    resnet_optimizer = torch.optim.AdamW(resnet.parameters(), lr=1e-4, weight_decay=1e-5)
    output = Path("runs") / f"seed{args.seed}_{name}" / "metrics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"arm={name} device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'} train_samples={len(train_set)} val_samples={len(val_set)} noisy_train_samples={int(noisy[train_indices].sum())} output={output}", flush=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        file.flush()
        for epoch in range(1, epochs + 1):
            started = time.monotonic()
            vit.train()
            resnet.train()
            loss_total = 0.0
            sample_total = 0
            gate_active_total = 0
            noisy_gate_active = 0
            noisy_total = 0
            for images, labels, _, noisy_mask in train_loader:
                labels = labels.to(device, non_blocking=True)
                images_vit = normalized(images, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), device)
                images_resnet = normalized(images, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), device)
                vit_optimizer.zero_grad(set_to_none=True)
                resnet_optimizer.zero_grad(set_to_none=True)
                vit_logits = vit(images_vit)
                resnet_logits = resnet(images_resnet)
                vit_prob = vit_logits.softmax(dim=1)
                resnet_prob = resnet_logits.softmax(dim=1)
                resnet_wins = vit_prob.gather(1, labels[:, None]).squeeze(1) <= resnet_prob.gather(1, labels[:, None]).squeeze(1)
                kl_vit = F.kl_div(F.log_softmax(vit_logits, dim=1), resnet_prob.detach(), reduction="none").sum(dim=1)
                kl_resnet = F.kl_div(F.log_softmax(resnet_logits, dim=1), vit_prob.detach(), reduction="none").sum(dim=1)
                distill_per_sample = torch.where(resnet_wins, kl_vit, kl_resnet)
                gate = (vit_logits.argmax(dim=1) == labels).float()
                applied_gate = gate if name == "gated" else torch.ones_like(gate)
                distill_loss = (applied_gate * distill_per_sample).mean()
                loss = F.cross_entropy(vit_logits, labels) + F.cross_entropy(resnet_logits, labels) + distill_loss
                loss.backward()
                vit_optimizer.step()
                resnet_optimizer.step()
                count = labels.numel()
                loss_total += loss.item() * count
                sample_total += count
                gate_active_total += gate.sum().item()
                noisy_mask = noisy_mask.to(device, non_blocking=True).bool()
                noisy_gate_active += gate[noisy_mask].sum().item()
                noisy_total += noisy_mask.sum().item()
            val_acc = evaluate(vit, val_loader, device)
            row = {
                "epoch": epoch,
                "train_loss": loss_total / sample_total,
                "val_acc": val_acc,
                "noisy_retention": noisy_gate_active / noisy_total if noisy_total else float("nan"),
                "gate_active_frac": gate_active_total / sample_total,
            }
            writer.writerow(row)
            file.flush()
            print(f"arm={name} epoch={epoch}/{epochs} train_loss={row['train_loss']:.6f} val_acc={val_acc:.6f} noisy_retention={row['noisy_retention']:.6f} gate_active_frac={row['gate_active_frac']:.6f} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    print(f"completed arm={name} csv={output}", flush=True)


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Epochs and batch size must be positive; workers cannot be negative")
    epochs = 1 if args.smoke_test else args.epochs
    base, train_indices, val_indices, observed, noisy = prepare_data(args)
    arms = ["ungated", "gated"] if args.arm == "both" else [args.arm]
    for arm in arms:
        run_arm(arm, args, base, train_indices, val_indices, observed, noisy, epochs)


if __name__ == "__main__":
    main()
