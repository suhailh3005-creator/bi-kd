from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = ROOT / "artifacts" / "plots"
REQUIRED = ["epoch", "train_loss", "val_acc", "noisy_retention", "gate_active_frac"]
SOURCES = {
    "ungated": ROOT / "runs" / "seed42_ungated" / "metrics.csv",
    "gated": ROOT / "runs" / "seed42_gated" / "metrics.csv",
}
STYLES = {
    "ungated": {"color": "#257de0", "marker": "o"},
    "gated": {"color": "#f47230", "marker": "s"},
}


def load_frame(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required metrics CSV is missing: {path}")
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if frame.empty:
        raise ValueError(f"{path} contains no rows")
    frame = frame[REQUIRED].apply(pd.to_numeric, errors="raise")
    if frame.isna().any().any():
        raise ValueError(f"{path} contains null values")
    if (frame["epoch"] % 1 != 0).any():
        raise ValueError(f"{path} contains non-integer epochs")
    frame["epoch"] = frame["epoch"].astype(int)
    return frame


def find_duplicates(frame):
    return sorted(frame.loc[frame["epoch"].duplicated(), "epoch"].unique().tolist())


def find_missing(frame, last_epoch):
    return sorted(set(range(1, last_epoch + 1)) - set(frame["epoch"]))


def plot_metric(frames, metric, ylabel, labels, stem, zero_floor):
    figure, axis = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for arm, frame in frames.items():
        ordered = frame.sort_values("epoch").set_index("epoch")[metric]
        spaced = ordered.reindex(range(ordered.index.min(), ordered.index.max() + 1))
        axis.plot(
            spaced.index,
            spaced.values,
            linewidth=2,
            markersize=5,
            label=f"{labels[arm]} (n={len(ordered)} epochs)",
            **STYLES[arm],
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.set_xticks(sorted(set().union(*(frame["epoch"] for frame in frames.values()))))
    if zero_floor:
        axis.set_ylim(bottom=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    for extension in ("pdf", "png"):
        figure.savefig(PLOT_DIR / f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(figure)


def print_audit(frames):
    last_epoch = max(int(frame["epoch"].max()) for frame in frames.values())
    print("| Arm | Source CSV | Min epoch | Max epoch | Rows | Peak val_acc (epoch) | Final val_acc (epoch) | Duplicate epochs | Missing epochs |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|")
    for arm, frame in frames.items():
        peak = frame.loc[frame["val_acc"].idxmax()]
        final = frame.loc[frame["epoch"].idxmax()]
        cells = [
            arm,
            str(SOURCES[arm]),
            frame["epoch"].min(),
            frame["epoch"].max(),
            len(frame),
            f"{peak['val_acc']} ({int(peak['epoch'])})",
            f"{final['val_acc']} ({int(final['epoch'])})",
            find_duplicates(frame) or "none",
            find_missing(frame, last_epoch) or "none",
        ]
        print("| " + " | ".join(str(cell) for cell in cells) + " |")


def main():
    frames = {arm: load_frame(path) for arm, path in SOURCES.items()}
    print_audit(frames)
    duplicated = {arm: find_duplicates(frame) for arm, frame in frames.items() if find_duplicates(frame)}
    if duplicated:
        raise ValueError(f"Duplicate epochs found: {duplicated}")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(
        [frame.assign(arm=arm, source_csv=str(SOURCES[arm].relative_to(ROOT))) for arm, frame in frames.items()],
        ignore_index=True,
    )
    summary[["arm", *REQUIRED, "source_csv"]].to_csv(PLOT_DIR / "plotted_epochs_summary.csv", index=False)
    plot_metric(
        frames,
        "val_acc",
        "ViT-Tiny validation accuracy (%)",
        {"ungated": "Ungated", "gated": "Gated"},
        "val_accuracy_per_epoch",
        False,
    )
    plot_metric(
        frames,
        "noisy_retention",
        "Fraction of noisy samples with gate active",
        {"ungated": "Ungated, gate measured only", "gated": "Gated, gate applied"},
        "noisy_retention_per_epoch",
        True,
    )


if __name__ == "__main__":
    main()
