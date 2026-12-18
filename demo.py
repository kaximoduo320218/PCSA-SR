"""Run PCSA-SR on the first bundled evaluation tile."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import predict


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(2, 4), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with np.load(ROOT / "data" / f"llewellyn24_x{args.scale}.npz") as data:
        lr = data["lr"][0]
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    input_path = output / f"example_lr_x{args.scale}.npy"
    np.save(input_path, lr)
    sys.argv = ["predict.py", "--input", str(input_path), "--output", str(output / f"example_hr_x{args.scale}.npy"),
                "--scale", str(args.scale), "--device", args.device]
    predict.main()


if __name__ == "__main__":
    main()
