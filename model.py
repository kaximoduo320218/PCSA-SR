"""PCSA-SR x2/x4 models and FDNA-CEM.

The EDSR residual backbone is adapted from Sanghyun Son's MIT-licensed
EDSR-PyTorch implementation. Module names match the released checkpoints.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import zoom
from torch import nn


TRAIN_MEAN_NT = -74.12433907498325
TRAIN_STD_NT = 157.13791711856817
HR_SIZE = 128


def conv(in_channels: int, out_channels: int, kernel_size: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)


class ResBlock(nn.Module):
    def __init__(self, n_feats: int):
        super().__init__()
        self.body = nn.Sequential(conv(n_feats, n_feats, 3), nn.ReLU(True), conv(n_feats, n_feats, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class Upsampler(nn.Sequential):
    def __init__(self, scale: int, n_feats: int):
        layers = []
        for _ in range(int(math.log2(scale))):
            layers.extend((conv(n_feats, 4 * n_feats, 3), nn.PixelShuffle(2)))
        super().__init__(*layers)


class TailPointwiseAdapter(nn.Module):
    def __init__(self, n_feats: int):
        super().__init__()
        self.adapter = nn.Sequential(nn.Conv2d(n_feats, 16, 1), nn.GELU(), nn.Conv2d(16, n_feats, 1))
        self.residual_gate = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_gate * self.adapter(x)


class ChannelLayerNorm(nn.Module):
    def __init__(self, n_feats: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_feats))
        self.bias = nn.Parameter(torch.zeros(n_feats))
        self.eps = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.weight[:, None, None] * normalized + self.bias[:, None, None]


class AdaptiveLocalGate(nn.Module):
    def __init__(self, n_feats: int):
        super().__init__()
        hidden_feats = max(n_feats // 8, 4)
        self.local = nn.Conv2d(n_feats, n_feats, 5, padding=2, groups=n_feats)
        self.context = nn.Conv2d(n_feats, n_feats, 7, padding=3, groups=n_feats)
        self.channel_mixer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(n_feats, hidden_feats, 1),
            nn.GELU(),
            nn.Conv2d(hidden_feats, n_feats, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_weight = torch.sigmoid(self.channel_mixer(x))
        return local_weight * self.local(x) + (1 - local_weight) * self.context(x)


class MultiScaleLargeKernelAttention(nn.Module):
    """The final x4 experiment uses one 11-pixel effective-kernel branch."""

    def __init__(self, n_feats: int):
        super().__init__()
        self.norm = ChannelLayerNorm(n_feats)
        self.scale = nn.Parameter(torch.zeros(1, n_feats, 1, 1))
        self.proj_first = nn.Conv2d(n_feats, 2 * n_feats, 1)
        self.proj_last = nn.Conv2d(n_feats, n_feats, 1)
        self.large_kernel_branches = nn.ModuleList((nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 7, padding=3, groups=n_feats),
            nn.Conv2d(n_feats, n_feats, 3, padding=2, dilation=2, groups=n_feats),
            nn.Conv2d(n_feats, n_feats, 1),
        ),))
        self.local_gate_branches = nn.ModuleList((AdaptiveLocalGate(n_feats),))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention, features = torch.chunk(self.proj_first(self.norm(x)), 2, dim=1)
        attention = self.large_kernel_branches[0](attention) * self.local_gate_branches[0](attention)
        return x + self.scale * self.proj_last(features * attention)


class MLKAOnlyBlock(nn.Module):
    def __init__(self, n_feats: int):
        super().__init__()
        self.mlka = MultiScaleLargeKernelAttention(n_feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlka(x)


class ConsistencyEnforcingModule(nn.Module):
    """Bicubic right-inverse correction with radial Wiener noise weighting."""

    def __init__(self, scale: int, noise_sigma_nt: float, spectral_bins: int = 8):
        super().__init__()
        if scale not in (2, 4) or noise_sigma_nt < 0 or spectral_bins <= 0:
            raise ValueError("Invalid scale, noise sigma or spectral bin count")
        identity = np.eye(HR_SIZE, dtype=np.float64)
        degradation = np.stack(
            [zoom(identity[:, index], zoom=1 / scale, order=3) for index in range(HR_SIZE)], axis=1
        )
        gram = degradation @ degradation.T
        right_inverse = degradation.T @ np.linalg.inv(gram)
        self.register_buffer("degradation", torch.from_numpy(degradation).float())
        self.register_buffer("right_inverse", torch.from_numpy(right_inverse).float())
        self.spectral_noise_sigma = noise_sigma_nt / TRAIN_STD_NT

        size = HR_SIZE // scale
        frequencies_y = np.fft.fftfreq(size)[:, None]
        frequencies_x = np.fft.rfftfreq(size)[None, :]
        radial_frequency = np.sqrt(frequencies_y**2 + frequencies_x**2)
        edges = np.linspace(0.0, float(radial_frequency.max()) + 1e-12, spectral_bins + 1)
        bin_index = np.searchsorted(edges, radial_frequency, side="right") - 1
        bin_index = np.clip(bin_index, 0, spectral_bins - 1)
        counts = np.bincount(bin_index.reshape(-1), minlength=spectral_bins).astype(np.float32)
        self.register_buffer("spectral_bin_index", torch.from_numpy(bin_index.reshape(-1).astype(np.int64)))
        self.register_buffer("spectral_bin_counts", torch.from_numpy(counts))

    def _filter_lr_error(self, lr_error: torch.Tensor) -> torch.Tensor:
        if self.spectral_noise_sigma == 0:
            return lr_error
        height, width = lr_error.shape[-2:]
        spectrum = torch.fft.rfft2(lr_error, dim=(-2, -1))
        power = spectrum.abs().pow(2) / float(height * width)
        batch_size = power.shape[0]
        bin_index = self.spectral_bin_index.to(power.device)
        expanded_index = bin_index.unsqueeze(0).expand(batch_size, -1)
        band_power = power.new_zeros(batch_size, self.spectral_bin_counts.numel())
        band_power.scatter_add_(1, expanded_index, power.reshape(batch_size, -1))
        counts = self.spectral_bin_counts.to(power.device, power.dtype)
        band_power = band_power / counts.unsqueeze(0)
        noise_power = self.spectral_noise_sigma**2
        signal_power = (band_power - noise_power).clamp_min(0.0)
        weights = signal_power / (signal_power + noise_power + 1e-12)
        weights = weights.gather(1, expanded_index).reshape_as(power)
        return torch.fft.irfft2(spectrum * weights, s=(height, width), dim=(-2, -1))

    def forward(self, sr: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
        expected_lr = self.degradation.shape[0]
        if sr.shape[1:] != (1, HR_SIZE, HR_SIZE) or lr.shape[1:] != (1, expected_lr, expected_lr):
            raise ValueError(f"Expected SR [N,1,128,128] and LR [N,1,{expected_lr},{expected_lr}]")
        sr_grid, lr_grid = sr[:, 0].float(), lr[:, 0].float()
        degradation = self.degradation.float()
        right_inverse = self.right_inverse.float()
        predicted_lr = degradation @ sr_grid @ degradation.t()
        lr_error = self._filter_lr_error(lr_grid - predicted_lr)
        correction = right_inverse @ lr_error @ right_inverse.t()
        return (sr_grid + correction).unsqueeze(1).to(dtype=sr.dtype)


class BackboneSR(nn.Module):
    """EDSR stage before adding the scale-specific trainable adapter."""

    def __init__(self, scale: int):
        super().__init__()
        if scale not in (2, 4):
            raise ValueError("Only x2 and x4 are supported")
        n_feats = 64
        self.head = nn.Sequential(conv(1, n_feats, 3))
        self.body = nn.Sequential(*(ResBlock(n_feats) for _ in range(16)), conv(n_feats, n_feats, 3))
        self.tail = nn.Sequential(Upsampler(scale, n_feats), conv(n_feats, 1, 3))

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        features = self.head(lr)
        return self.tail(self.body(features) + features)


class MagneticSR(nn.Module):
    def __init__(self, scale: int, noise_sigma_nt: float = 0.0, use_cem: bool = True):
        super().__init__()
        if scale not in (2, 4):
            raise ValueError("Only x2 and x4 are supported")
        n_feats = 64
        self.scale = scale
        self.head = nn.Sequential(conv(1, n_feats, 3))
        self.body = nn.Sequential(*(ResBlock(n_feats) for _ in range(16)), conv(n_feats, n_feats, 3))
        if scale == 2:
            self.tail_1x1_adapter = TailPointwiseAdapter(n_feats)
        else:
            self.large_scale_mlka_only_blocks = nn.ModuleList(MLKAOnlyBlock(n_feats) for _ in range(8))
        self.tail = nn.Sequential(Upsampler(scale, n_feats), conv(n_feats, 1, 3))
        self.cem = ConsistencyEnforcingModule(scale, noise_sigma_nt) if use_cem else None

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        features = self.head(lr)
        if self.scale == 2:
            residual = self.body(features)
        else:
            residual = features
            for block_index, block in enumerate(self.body[:-1], start=1):
                residual = block(residual)
                if block_index % 2 == 0:
                    residual = self.large_scale_mlka_only_blocks[block_index // 2 - 1](residual)
            residual = self.body[-1](residual)
        residual = residual + features
        if self.scale == 2:
            residual = self.tail_1x1_adapter(residual)
        sr = self.tail(residual)
        return self.cem(sr, lr) if self.cem is not None else sr


def load_model(scale: int, noise_sigma_nt: float = 0.0, device: str = "cpu", weights: Path | None = None) -> MagneticSR:
    if weights is None:
        weights = Path(__file__).resolve().parent / "weights" / f"x{scale}.pt"
    model = MagneticSR(scale, noise_sigma_nt)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = {key for key in model.state_dict() if key.startswith("cem.")}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
    return model.to(device).eval()
