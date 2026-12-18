"""Reproduce PCSA-SR RMSE, PSNR and SSIM on the 24-tile set."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

from model import TRAIN_MEAN_NT, TRAIN_STD_NT, load_model


ROOT = Path(__file__).resolve().parent


def evaluate(scale: int, sigma: float, seed: int, data_path: Path, device: str) -> list[dict]:
    with np.load(data_path) as data:
        lr = np.asarray(data["lr"], dtype=np.float64)
        hr = np.asarray(data["hr"], dtype=np.float64)
        patch_ids = np.asarray(data["patch_id"], dtype=np.int64)
        mean, std = float(data["mean"]), float(data["std"])
    if lr.shape != (24, 128 // scale, 128 // scale) or hr.shape != (24, 128, 128):
        raise ValueError("Expected 24 paired 128-pixel HR tiles and matching LR tiles")
    if not np.isclose(mean, TRAIN_MEAN_NT) or not np.isclose(std, TRAIN_STD_NT):
        raise ValueError("Normalization statistics do not match the checkpoint")
    if not np.isfinite(lr).all() or not np.isfinite(hr).all():
        raise ValueError("Data contain non-finite values")
    model = load_model(scale, sigma, device)
    shave = scale + 6
    rows = []
    with torch.inference_mode():
        for patch_id, lr_tile, hr_tile in zip(patch_ids, lr, hr):
            if sigma:
                rng = np.random.default_rng(seed + int(patch_id) + 100000 * scale)
                lr_tile = lr_tile + sigma * rng.standard_normal(lr_tile.shape)
            input_tensor = torch.from_numpy(((lr_tile - mean) / std).astype(np.float32))[None, None].to(device)
            prediction = model(input_tensor).cpu().numpy()[0, 0]
            target = ((hr_tile - mean) / std).astype(np.float32)
            difference = (prediction - target)[shave:-shave, shave:-shave]
            mse_normalized = float(np.mean(difference.astype(np.float32) ** 2))
            reference = target[shave:-shave, shave:-shave]
            estimated = prediction[shave:-shave, shave:-shave]
            dynamic_range = float(reference.max() - reference.min()) or 1e-6
            rows.append({
                "patch_id": int(patch_id),
                "rmse_nt": float(np.sqrt(mse_normalized) * std),
                "psnr_db": -10 * np.log10(mse_normalized) if mse_normalized else 100.0,
                "ssim": float(structural_similarity(reference, estimated, data_range=dynamic_range)),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(2, 4), required=True)
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="LR Gaussian noise SD in nT")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data", type=Path, help="NPZ with lr, hr, patch_id, mean and std")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--per-tile-csv", type=Path)
    args = parser.parse_args()
    if args.noise_sigma < 0 or args.seed < 0:
        parser.error("Noise sigma and seed must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    data_path = args.data or ROOT / "data" / f"llewellyn24_x{args.scale}.npz"
    rows = evaluate(args.scale, args.noise_sigma, args.seed, data_path, args.device)
    if args.per_tile_csv:
        args.per_tile_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.per_tile_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"x{args.scale}, sigma={args.noise_sigma:g} nT, seed={args.seed}, n={len(rows)}")
    for key in ("rmse_nt", "psnr_db", "ssim"):
        print(f"{key}: {np.mean([row[key] for row in rows]):.6f}")


if __name__ == "__main__":
    main()
