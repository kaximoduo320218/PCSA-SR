"""Train PCSA-SR x2/x4 in two stages.

Run the backbone stage first, then the scale-specific final stage. FDNA-CEM
is a deterministic inference module and is deliberately disabled here.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Dataset

from model import BackboneSR, MagneticSR, TRAIN_MEAN_NT, TRAIN_STD_NT


ROOT = Path(__file__).resolve().parent


class MagneticPairs(Dataset):
    def __init__(self, path: Path, scale: int, training: bool):
        with np.load(path, allow_pickle=False) as archive:
            self.lr = archive["lr"]
            self.hr = archive["hr"]
        expected_lr = (len(self.hr), 128 // scale, 128 // scale)
        if self.hr.shape != (len(self.hr), 128, 128) or self.lr.shape != expected_lr:
            raise ValueError(f"Unexpected paired tile shapes in {path}")
        if len(self.hr) == 0:
            raise ValueError(f"Empty dataset: {path}")
        self.training = training

    def __len__(self) -> int:
        return len(self.hr)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        lr = self.lr[index].copy()
        hr = self.hr[index]
        if self.training:
            noise_sigma = random.uniform(0.5, 2.0)
            lr += np.random.normal(0.0, noise_sigma, lr.shape)
        lr = ((lr - TRAIN_MEAN_NT) / TRAIN_STD_NT).astype(np.float32, copy=False)
        hr = ((hr - TRAIN_MEAN_NT) / TRAIN_STD_NT).astype(np.float32, copy=False)
        return torch.from_numpy(lr[None]), torch.from_numpy(hr[None])


class PhysicsLoss(nn.Module):
    def __init__(self, vd1_weight: float, up_weight: float, grid_spacing: float = 100.0):
        super().__init__()
        self.vd1_weight = vd1_weight
        self.up_weight = up_weight
        self.grid_spacing = grid_spacing
        self._wavenumbers: dict[tuple, torch.Tensor] = {}

    def _k(self, field: torch.Tensor) -> torch.Tensor:
        height, width = field.shape[-2:]
        key = (height, width, field.device, field.dtype)
        if key not in self._wavenumbers:
            fy = torch.fft.fftfreq(height, d=self.grid_spacing, device=field.device)
            fx = torch.fft.fftfreq(width, d=self.grid_spacing, device=field.device)
            ky, kx = torch.meshgrid(fy, fx, indexing="ij")
            self._wavenumbers[key] = (2 * math.pi * torch.sqrt(kx.square() + ky.square())).to(field.dtype)
        return self._wavenumbers[key]

    def _filtered(self, field: torch.Tensor, multiplier: torch.Tensor) -> torch.Tensor:
        return torch.fft.ifft2(torch.fft.fft2(field, dim=(-2, -1)) * multiplier, dim=(-2, -1)).real

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        loss = F.l1_loss(sr, hr)
        if self.vd1_weight:
            k = self._k(sr)
            sr_real = sr * TRAIN_STD_NT + TRAIN_MEAN_NT
            hr_real = hr * TRAIN_STD_NT + TRAIN_MEAN_NT
            vd1_sr = self._filtered(sr_real, k) * (self.grid_spacing / TRAIN_STD_NT)
            vd1_hr = self._filtered(hr_real, k) * (self.grid_spacing / TRAIN_STD_NT)
            loss = loss + self.vd1_weight * F.l1_loss(vd1_sr[..., 16:-16, 16:-16],
                                                     vd1_hr[..., 16:-16, 16:-16])
        if self.up_weight:
            upward_filter = torch.exp(-self._k(sr) * 200.0)
            loss = loss + self.up_weight * F.l1_loss(self._filtered(sr, upward_filter),
                                                    self._filtered(hr, upward_filter))
        return loss


def stage_settings(scale: int, stage: str) -> tuple[int, float, tuple[int, ...], float, float]:
    if stage == "backbone":
        return 200, 1e-4, (100, 150), 0.02 if scale == 2 else 0.05, 0.03 if scale == 2 else 0.02
    if scale == 2:
        return 70, 1e-5, (30, 50), 0.0, 0.0
    return 150, 1e-5, (100,), 0.05, 0.01


def build_model(scale: int, stage: str, backbone_weights: Path | None) -> nn.Module:
    if stage == "backbone":
        return BackboneSR(scale)
    model = MagneticSR(scale, use_cem=False)
    if backbone_weights is not None:
        state = torch.load(backbone_weights, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(state, strict=False)
        prefix = "tail_1x1_adapter." if scale == 2 else "large_scale_mlka_only_blocks."
        expected = {key for key in model.state_dict() if key.startswith(prefix)}
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise RuntimeError(f"Backbone checkpoint does not match final model: {incompatible}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("tail_1x1_adapter." if scale == 2
                                               else "large_scale_mlka_only_blocks."))
    return model


@torch.no_grad()
def validation_rmse(model: nn.Module, loader: DataLoader, scale: int, device: torch.device) -> float:
    model.eval()
    shave = scale + 6
    scores = []
    for lr, hr in loader:
        sr = model(lr.to(device))
        diff = (sr - hr.to(device))[..., shave:-shave, shave:-shave]
        scores.extend((diff.square().mean(dim=(-2, -1, -3)).sqrt() * TRAIN_STD_NT).cpu().tolist())
    return float(np.mean(scores))


def rng_state(loader_generator: torch.Generator) -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "loader": loader_generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict, loader_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state["torch"])
    loader_generator.set_state(state["loader"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train(args: argparse.Namespace) -> Path:
    if args.seed < 0 or args.batch_size <= 0 or args.workers < 0 or args.max_steps < 0:
        raise ValueError("Seed, batch size, workers, or max steps are invalid")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")

    default_epochs, default_lr, milestones, vd1_weight, up_weight = stage_settings(args.scale, args.stage)
    epochs = args.epochs if args.epochs is not None else default_epochs
    if epochs <= 0:
        raise ValueError("Epochs must be positive")
    stage_dir = args.output_dir / f"x{args.scale}" / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    backbone_weights = None
    if args.stage == "final" and args.resume is None:
        backbone_weights = args.backbone_weights or args.output_dir / f"x{args.scale}" / "backbone" / "best.pt"
        if not backbone_weights.is_file():
            raise FileNotFoundError(f"Train the backbone stage first: {backbone_weights}")
    model = build_model(args.scale, args.stage, backbone_weights).to(device)
    criterion = PhysicsLoss(vd1_weight, up_weight)
    optimizer = Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr or default_lr,
                     betas=(0.9, 0.999), eps=1e-8)
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.5)
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_data = MagneticPairs(args.train_data or args.data_dir / f"train_x{args.scale}.npz", args.scale, True)
    val_data = MagneticPairs(args.val_data or args.data_dir / f"val_x{args.scale}.npz", args.scale, False)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, generator=loader_generator, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=0)

    start_epoch, best_rmse = 1, float("inf")
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (checkpoint["stage"], checkpoint["scale"]) != (args.stage, args.scale):
            raise ValueError("Resume checkpoint stage/scale does not match command")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_rmse = checkpoint["best_rmse"]
        restore_rng(checkpoint["rng"], loader_generator)

    metrics_path = stage_dir / "metrics.csv"
    with metrics_path.open("a" if args.resume else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("epoch", "lr", "train_loss", "val_rmse_nt"))
        if not args.resume:
            writer.writeheader()
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            running_loss, steps = 0.0, 0
            current_lr = optimizer.param_groups[0]["lr"]
            for lr, hr in train_loader:
                lr, hr = lr.to(device), hr.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(lr), hr)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach())
                steps += 1
                if args.max_steps and steps >= args.max_steps:
                    break
            score = validation_rmse(model, val_loader, args.scale, device)
            if score < best_rmse:
                best_rmse = score
                torch.save(model.state_dict(), stage_dir / "best.pt")
            scheduler.step()
            writer.writerow({"epoch": epoch, "lr": current_lr,
                             "train_loss": running_loss / steps, "val_rmse_nt": score})
            stream.flush()
            torch.save({"stage": args.stage, "scale": args.scale, "epoch": epoch,
                        "best_rmse": best_rmse, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "rng": rng_state(loader_generator)}, stage_dir / "last.ckpt")
            print(f"x{args.scale} {args.stage} epoch {epoch}/{epochs}: "
                  f"loss={running_loss / steps:.6f}, val RMSE={score:.6f} nT, best={best_rmse:.6f} nT",
                  flush=True)
    return stage_dir / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(2, 4), required=True)
    parser.add_argument("--stage", choices=("backbone", "final"), required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "training")
    parser.add_argument("--backbone-weights", type=Path)
    parser.add_argument("--resume", type=Path, help="Stage-specific last.ckpt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="Override the recorded stage length")
    parser.add_argument("--lr", type=float, help="Override the recorded initial learning rate")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke-test limit per epoch; 0 uses all batches")
    args = parser.parse_args()
    if args.lr is not None and args.lr <= 0:
        parser.error("Learning rate must be positive")
    print(f"Saved best weights to {train(args)}")


if __name__ == "__main__":
    main()
