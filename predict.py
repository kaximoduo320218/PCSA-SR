"""Super-resolve a physical-unit, single-channel LR grid with PCSA-SR."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from model import TRAIN_MEAN_NT, TRAIN_STD_NT, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="LR .npy grid in nT")
    parser.add_argument("--output", type=Path, required=True, help="HR .npy grid in nT")
    parser.add_argument("--scale", type=int, choices=(2, 4), required=True)
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="Estimated LR noise SD in nT")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.noise_sigma < 0:
        parser.error("--noise-sigma must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    lr = np.load(args.input, allow_pickle=False)
    expected = 128 // args.scale
    if lr.shape != (expected, expected) or not np.isfinite(lr).all():
        parser.error(f"Input must be a finite {expected}x{expected} grid in nT")
    model = load_model(args.scale, args.noise_sigma, args.device)
    tensor = torch.from_numpy(((lr - TRAIN_MEAN_NT) / TRAIN_STD_NT).astype(np.float32))[None, None].to(args.device)
    with torch.inference_mode():
        hr = model(tensor).cpu().numpy()[0, 0] * TRAIN_STD_NT + TRAIN_MEAN_NT
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, hr)
    print(f"Wrote {hr.shape[0]}x{hr.shape[1]} nT grid to {args.output}")


if __name__ == "__main__":
    main()
