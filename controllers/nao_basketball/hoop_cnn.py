"""HoopNet: a small CNN that tells which hoop setup (LOW / MEDIUM / HIGH) the NAO is facing,
from one CameraTop image taken at the shooting spot.

This file is shared by train_hoop_cnn.py (training) and nao_basketball.py (inference inside
Webots), so both sides prepare images in exactly the same way.

Check a trained model on saved images:
    python hoop_cnn.py hoop_cnn.pt ../../dataset/HIGH/some_image.png
"""
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hoop_setup import LABELS

CLASSES = LABELS          # ("LOW", "MEDIUM", "HIGH"): output i of the network = CLASSES[i]
INPUT_HW = (120, 160)     # (height, width) the network sees = CameraTop's default resolution


# --------------------------------------------------------------------------- model
def conv_block(c_in, c_out):
    """3x3 convolution -> batch norm -> ReLU -> 2x2 max pool (halves height and width)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class HoopNet(nn.Module):
    """A convolutional backbone shared by every task, plus one output head per task.

    There is one head for now: 3-way hoop classification. A second head (for example the
    ball's position, for the one-CNN-two-heads plan) would read the same backbone features.
    """

    def __init__(self, num_classes=len(CLASSES), width=16, dropout=0.3):
        super().__init__()
        w = width
        self.width = width
        self.backbone = nn.Sequential(
            conv_block(3, w),          # 120x160 -> 60x80
            conv_block(w, 2 * w),      # -> 30x40
            conv_block(2 * w, 4 * w),  # -> 15x20
            conv_block(4 * w, 4 * w),  # -> 7x10
            # Pool to a coarse 4x5 grid rather than one number per channel: WHERE the hoop is in
            # the image and how big it looks is exactly what tells the three setups apart.
            nn.AdaptiveAvgPool2d((4, 5)),
            nn.Flatten(),
        )
        self.hoop_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(4 * w * 4 * 5, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.hoop_head(self.backbone(x))  # logits, shape (batch, num_classes)


# --------------------------------------------------------------------------- preprocessing
def to_uint8_chw(rgb):
    """HxWx3 uint8 RGB image (numpy) -> 3xHxW uint8 tensor resized to INPUT_HW if needed."""
    x = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1)
    if tuple(x.shape[1:]) != INPUT_HW:
        shrinking = x.shape[1] >= INPUT_HW[0] and x.shape[2] >= INPUT_HW[1]
        y = F.interpolate(x[None].float(), size=INPUT_HW, mode="area" if shrinking else "bilinear")
        x = y[0].round().clamp(0, 255).to(torch.uint8)
    return x


def standardize(x01, mean, std):
    """Float images in [0, 1], shape (..., 3, H, W) -> zero mean, unit variance per channel."""
    m = torch.tensor(mean, dtype=x01.dtype, device=x01.device).view(3, 1, 1)
    s = torch.tensor(std, dtype=x01.dtype, device=x01.device).view(3, 1, 1)
    return (x01 - m) / s


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, mean, std, meta=None):
    torch.save({
        "format": "hoopnet-v1",
        "state_dict": model.state_dict(),
        "classes": list(CLASSES),
        "input_hw": list(INPUT_HW),
        "width": int(model.width),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "meta": dict(meta or {}),
    }, path)


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch older than 1.13 has no weights_only argument
        return torch.load(path, map_location="cpu")


class HoopClassifier:
    """Loads a trained model once; predict() takes the robot's RGB camera image."""

    def __init__(self, path, threads=1):
        torch.set_num_threads(threads)  # one inference per run: don't fight Webots for the CPU
        ckpt = load_checkpoint(path)
        if list(ckpt["classes"]) != list(CLASSES):
            raise ValueError(f"{path} was trained on classes {ckpt['classes']}, expected {list(CLASSES)}.")
        if tuple(ckpt["input_hw"]) != INPUT_HW:
            raise ValueError(f"{path} expects {ckpt['input_hw']} images but INPUT_HW is {INPUT_HW}.")
        self.model = HoopNet(width=ckpt.get("width", 16))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.meta = ckpt.get("meta", {})

    @torch.no_grad()
    def predict(self, rgb):
        """rgb: HxWx3 uint8 array. Returns (label, [probability of each class in CLASSES])."""
        x = standardize(to_uint8_chw(rgb)[None].float() / 255.0, self.mean, self.std)
        probs = torch.softmax(self.model(x), dim=1)[0]
        return CLASSES[int(probs.argmax())], [float(p) for p in probs]


def _main(argv):
    if len(argv) < 3:
        print("usage: python hoop_cnn.py MODEL.pt IMAGE.png [IMAGE.png ...]")
        return 1
    from PIL import Image

    classifier = HoopClassifier(argv[1])
    for path in argv[2:]:
        label, probs = classifier.predict(np.asarray(Image.open(path).convert("RGB")))
        scores = "  ".join(f"{c}={p:.2f}" for c, p in zip(CLASSES, probs))
        print(f"{path}: {label}   ({scores})")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
