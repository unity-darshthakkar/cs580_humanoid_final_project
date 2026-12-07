"""Train HoopNet to recognize the hoop setup (LOW / MEDIUM / HIGH) from NAO camera images.

The images come from nao_basketball.py: press C at the shooting spot (keyboard mode) or run
MODE = "collect". Each capture writes <dataset>/<LABEL>/<session>_<LABEL>_<k>.png and adds a
row to <dataset>/manifest.csv.

    python train_hoop_cnn.py                     # dataset in ../../dataset, model -> ./hoop_cnn.pt
    python train_hoop_cnn.py --epochs 40 --data D:/path/to/dataset

The split is by capture session, not by image: all images of one session come from the same
robot pose, so a random split would put near-copies of the test images into training and
make the accuracy look better than it really is.

Writes next to the model: training_curves.png, confusion_matrix.png, sample_images.png and
training_report.txt (handy for the slides and the final report).
"""
import argparse
import copy
import csv
import math
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from hoop_cnn import CLASSES, INPUT_HW, HoopNet, save_checkpoint, standardize, to_uint8_chw

HERE = os.path.dirname(os.path.abspath(__file__))

# Chart colors: the first two slots of a colorblind-safe categorical palette + one blue ramp.
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def parse_args():
    p = argparse.ArgumentParser(description="Train the hoop-setup CNN.")
    p.add_argument("--data", default=os.path.join(HERE, "..", "..", "dataset"),
                   help="dataset folder with manifest.csv (default: ../../dataset)")
    p.add_argument("--out", default=os.path.join(HERE, "hoop_cnn.pt"), help="where to save the model")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=16, help="channels in the first conv layer")
    p.add_argument("--val-frac", type=float, default=0.15, help="fraction of sessions for validation")
    p.add_argument("--test-frac", type=float, default=0.15, help="fraction of sessions for the test set")
    p.add_argument("--patience", type=int, default=8, help="stop after this many epochs without improvement")
    p.add_argument("--no-augment", action="store_true", help="turn off random shifts/brightness changes")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# --------------------------------------------------------------------------- data
def read_rows(data_dir):
    """Rows of manifest.csv, or (fallback) every image found in <data_dir>/<LABEL>/ folders."""
    manifest = os.path.join(data_dir, "manifest.csv")
    if os.path.exists(manifest):
        with open(manifest, newline="") as f:
            return list(csv.DictReader(f))
    rows = []
    for label in CLASSES:
        folder = os.path.join(data_dir, label)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                # File names look like <session>_<LABEL>_<k>.png
                rows.append({"file": f"{label}/{name}", "label": label,
                             "session": name.rsplit("_", 2)[0], "jitter": "1"})
    return rows


def load_dataset(data_dir):
    from PIL import Image

    rows = read_rows(data_dir)
    if not rows:
        raise SystemExit(f"No images found in {os.path.abspath(data_dir)}. "
                         "Collect some first (key C at the shooting spot, or MODE = 'collect').")
    images, labels, sessions, base, files, pitches = [], [], [], [], [], []
    skipped = 0
    for r in rows:
        path = os.path.join(data_dir, r["file"])
        if r.get("label") not in CLASSES or not os.path.exists(path):
            skipped += 1
            continue
        images.append(to_uint8_chw(np.asarray(Image.open(path).convert("RGB"))))
        labels.append(CLASSES.index(r["label"]))
        sessions.append(r.get("session") or "unknown")
        base.append(r.get("jitter", "1") == "0")  # the no-jitter image of each capture
        files.append(r["file"])
        if r.get("jitter") == "0" and r.get("head_pitch"):
            pitches.append(round(float(r["head_pitch"]), 3))
    if skipped:
        print(f"Skipped {skipped} manifest rows (missing file or unknown label).")
    head_pitch = Counter(pitches).most_common(1)[0][0] if pitches else None
    return {
        "x": torch.stack(images),         # uint8, N x 3 x H x W
        "y": torch.tensor(labels),
        "sessions": sessions,
        "base": base,
        "files": files,
        "head_pitch": head_pitch,
    }


def split_by_session(sessions, labels, val_frac, test_frac, seed):
    """Index lists (train, val, test) and a note saying how the split was made."""
    rng = random.Random(seed)
    unique = sorted(set(sessions))
    rng.shuffle(unique)
    n = len(unique)
    if n >= 3:
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        if n_test + n_val > n - 1:
            n_test, n_val = 1, 1
        test_s = set(unique[:n_test])
        val_s = set(unique[n_test:n_test + n_val])
        split = {"train": [], "val": [], "test": []}
        for i, s in enumerate(sessions):
            split["test" if s in test_s else "val" if s in val_s else "train"].append(i)
        note = f"by session ({n - n_test - n_val} train / {n_val} val / {n_test} test sessions)"
        return split["train"], split["val"], split["test"], note

    # Too few sessions to split them: split images instead, per class.
    print(f"WARNING: only {n} capture session(s), so the split is by image and the test accuracy "
          "will be optimistic. Capture in more runs (or use MODE = 'collect') before trusting it.")
    split = {"train": [], "val": [], "test": []}
    for c in range(len(CLASSES)):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        n_test = max(1, round(len(idx) * test_frac))
        n_val = max(1, round(len(idx) * val_frac))
        split["test"] += idx[:n_test]
        split["val"] += idx[n_test:n_test + n_val]
        split["train"] += idx[n_test + n_val:]
    return split["train"], split["val"], split["test"], "by image (too few sessions)"


def channel_stats(x_uint8, idx, chunk=256):
    """Per-channel mean and std of the training images, in [0, 1] units."""
    total, total_sq, count = torch.zeros(3), torch.zeros(3), 0
    for start in range(0, len(idx), chunk):
        xb = x_uint8[idx[start:start + chunk]].float() / 255.0
        total += xb.sum(dim=(0, 2, 3))
        total_sq += (xb ** 2).sum(dim=(0, 2, 3))
        count += xb.shape[0] * xb.shape[2] * xb.shape[3]
    mean = total / count
    std = (total_sq / count - mean ** 2).clamp_min(1e-6).sqrt()
    return mean.tolist(), std.tolist()


def augment(x):
    """Small random changes to a batch of [0, 1] images (B x 3 x H x W).

    Geometry: shift a few pixels, rotate up to 2 degrees, zoom up to 3%: the robot never stops
    in exactly the same pose. Kept small on purpose: the hoop's size and height in the image
    are the cues that separate the classes (MEDIUM and HIGH sit on the same line of sight and
    differ mostly in apparent size, about 20%).
    Color: brightness/contrast +-15%, slight per-channel tint and noise.
    """
    b = x.shape[0]

    def uniform(*shape, scale):
        return (torch.rand(*shape) * 2 - 1) * scale

    angle = uniform(b, scale=math.radians(2.0))
    zoom = 1 + uniform(b, scale=0.03)
    tx, ty = uniform(b, scale=0.06), uniform(b, scale=0.04)  # fractions of half the image size
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    contrast = 1 + uniform(b, 1, 1, 1, scale=0.15)
    brightness = 1 + uniform(b, 1, 1, 1, scale=0.15)
    tint = 1 + uniform(b, 3, 1, 1, scale=0.04)
    x = ((x - mean) * contrast + mean) * brightness * tint
    x = x + torch.randn_like(x) * 0.01
    return x.clamp_(0.0, 1.0)


# --------------------------------------------------------------------------- training
def run_epoch(model, data, idx, mean, std, device, batch, optimizer=None, use_augment=False):
    """One pass over idx. Trains if an optimizer is given. Returns (loss, accuracy, predictions)."""
    training = optimizer is not None
    model.train(training)
    idx = torch.as_tensor(idx)
    order = idx[torch.randperm(len(idx))] if training else idx
    loss_sum, correct, preds = 0.0, 0, torch.empty(len(order), dtype=torch.long)
    for start in range(0, len(order), batch):
        b = order[start:start + batch]
        xb = data["x"][b].float() / 255.0
        if use_augment:
            xb = augment(xb)
        xb = standardize(xb, mean, std).to(device)
        yb = data["y"][b].to(device)
        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05 if training else 0.0)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        p = logits.argmax(dim=1)
        loss_sum += loss.item() * len(b)
        correct += (p == yb).sum().item()
        preds[start:start + len(b)] = p.cpu()
    return loss_sum / max(1, len(order)), correct / max(1, len(order)), preds


def confusion(true, pred, k=len(CLASSES)):
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    return cm


def format_confusion(cm):
    width = max(8, max(len(c) for c in CLASSES) + 2)
    lines = ["true \\ predicted".ljust(18) + "".join(c.rjust(width) for c in CLASSES)]
    for i, c in enumerate(CLASSES):
        lines.append(c.ljust(18) + "".join(str(v).rjust(width) for v in cm[i]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures
def save_figures(out_dir, history, cm, data, test_idx, test_acc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print("matplotlib not installed: skipping the figures (pip install matplotlib).")
        return []

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    paths = []

    # 1. Learning curves: loss and accuracy in two panels (different scales, so no shared axis).
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(epochs, [h["train_" + key] for h in history], color=TRAIN_COLOR, lw=2, label="train")
        ax.plot(epochs, [h["val_" + key] for h in history], color=VAL_COLOR, lw=2, label="validation")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("epoch")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    paths.append(path)

    # 2. Confusion matrix on the test set.
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(1, cm.max()))
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            dark_cell = cm[i, j] > 0.55 * max(1, cm.max())
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="#ffffff" if dark_cell else INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Test set: {test_acc:.1%} correct ({cm.sum()} images)", loc="left", color=INK)
    fig.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    paths.append(path)

    # 3. What the robot sees: a few test images per class (no-jitter ones first).
    per_class = 4
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(1.9 * per_class, 1.45 * len(CLASSES) + 0.35))
    for c, label in enumerate(CLASSES):
        idx = [i for i in test_idx if data["y"][i] == c]
        idx = sorted(idx, key=lambda i: not data["base"][i])[:per_class]
        for k in range(per_class):
            ax = axes[c][k]
            ax.axis("off")
            if k < len(idx):
                ax.imshow(data["x"][idx[k]].permute(1, 2, 0).numpy())
        axes[c][0].text(-0.06, 0.5, label, transform=axes[c][0].transAxes, ha="right", va="center",
                        color=INK, fontsize=10)
    fig.suptitle("CameraTop at the shooting spot (test images)", x=0.02, ha="left", color=INK, fontsize=10)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.01, top=0.92, wspace=0.04, hspace=0.06)
    path = os.path.join(out_dir, "sample_images.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    paths.append(path)
    return paths


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_dataset(args.data)
    labels = data["y"].tolist()
    print(f"Loaded {len(labels)} images from {os.path.abspath(args.data)}: "
          + ", ".join(f"{c} {labels.count(i)}" for i, c in enumerate(CLASSES))
          + f"; {len(set(data['sessions']))} sessions.")
    if data["head_pitch"] is not None:
        print(f"Images were taken with head pitch {data['head_pitch']:+.3f} rad.")

    train_idx, val_idx, test_idx, split_note = split_by_session(
        data["sessions"], labels, args.val_frac, args.test_frac, args.seed)
    print(f"Split {split_note}: {len(train_idx)} train, {len(val_idx)} val, {len(test_idx)} test images.")
    if not (train_idx and val_idx and test_idx):
        raise SystemExit("Not enough data to make train/val/test sets. Collect more images.")

    mean, std = channel_stats(data["x"], train_idx)
    model = HoopNet(width=args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"HoopNet: {n_params:,} parameters, input {INPUT_HW[0]}x{INPUT_HW[1]}, training on {device}.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history, best_state, best_key, best_epoch, waited = [], None, None, 0, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _ = run_epoch(model, data, train_idx, mean, std, device, args.batch,
                                       optimizer, use_augment=not args.no_augment)
        va_loss, va_acc, _ = run_epoch(model, data, val_idx, mean, std, device, args.batch)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        key = (va_acc, -va_loss)  # best = highest val accuracy, then lowest val loss
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch, waited = key, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        print(f"epoch {epoch:3d}   train loss {tr_loss:.3f} acc {tr_acc:6.1%}   "
              f"val loss {va_loss:.3f} acc {va_acc:6.1%}" + ("   *" if improved else ""))
        if waited >= args.patience:
            print(f"No improvement for {args.patience} epochs: stopping.")
            break

    model.load_state_dict(best_state)
    te_loss, te_acc, te_pred = run_epoch(model, data, test_idx, mean, std, device, args.batch)
    true = [labels[i] for i in test_idx]
    pred = te_pred.tolist()
    cm = confusion(true, pred)
    base = [k for k, i in enumerate(test_idx) if data["base"][i]]
    base_acc = sum(pred[k] == true[k] for k in base) / len(base) if base else None
    wrong = [(data["files"][i], CLASSES[true[k]], CLASSES[pred[k]])
             for k, i in enumerate(test_idx) if pred[k] != true[k]]

    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "camera": "CameraTop",
        "capture_head_pitch": data["head_pitch"],
        "split": split_note,
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "best_epoch": best_epoch,
        "val_accuracy": float(best_key[0]),
        "test_accuracy": float(te_acc),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_checkpoint(args.out, model.cpu(), mean, std, meta)

    report = [
        f"HoopNet trained {meta['trained_at']} ({time.time() - started:.0f} s, best epoch {best_epoch})",
        f"Data: {len(labels)} images, {len(set(data['sessions']))} sessions, split {split_note}",
        f"Validation accuracy: {best_key[0]:.1%}",
        f"Test accuracy: {te_acc:.1%} ({len(test_idx)} images, loss {te_loss:.3f})",
    ]
    if base_acc is not None:
        report.append(f"Test accuracy on the no-jitter images (closest to a real run): "
                      f"{base_acc:.1%} ({len(base)} images)")
    report += ["", "Confusion matrix (test set):", format_confusion(cm)]
    if wrong:
        report += ["", f"Misclassified test images ({len(wrong)}):"]
        report += [f"  {f}: true {t}, predicted {p}" for f, t, p in wrong[:30]]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    figures = save_figures(out_dir, history, cm, data, test_idx, te_acc)
    report += ["", f"Model saved to {os.path.abspath(args.out)}"] + [f"Figure: {p}" for p in figures]
    text = "\n".join(report)
    with open(os.path.join(out_dir, "training_report.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
