# PCSA-SR

A Physics-Constrained and Scale-Adapted Method for Super-Resolution of Residual Geomagnetic Maps.

This repository provides the x2 and x4 models, training and evaluation code, pretrained checkpoints, and paired residual-magnetic-grid data. The high-resolution (HR) grids have 100 m spacing; the low-resolution (LR) inputs have 200 m (x2) or 400 m (x4) spacing.

## Method

- A 16-block EDSR backbone is trained with reconstruction, first-vertical-derivative, and upward-continuation losses.
- With the backbone frozen, x2 uses a gated pointwise channel adapter before upsampling; x4 inserts eight adaptive local-gated large-kernel attention blocks into the residual body.
- A frequency-domain, noise-aware consistency module (FDNA-CEM) corrects the reconstructed grid using the LR observation and the assumed LR noise standard deviation.

## Repository structure

```text
PCSA-SR/
|-- data/              # Training, Dawson validation, and Llewellyn test pairs
|-- weights/           # Released x2 and x4 model parameters
|-- images/            # Llewellyn test-area examples shown below
|-- model.py           # Networks and FDNA-CEM
|-- train.py           # Backbone and scale-adapter training
|-- evaluate.py        # RMSE, PSNR, and SSIM on paired test tiles
|-- predict.py         # Super-resolution of one LR .npy grid
|-- demo.py            # Inference on a bundled test tile
|-- tests/             # Release and training checks
|-- DATA.md            # Dataset splits, survey sources, and normalization
|-- TRAINING.md        # Training settings and checkpoints
`-- USER_GUIDE.md      # Input, output, and metric definitions
```

## Installation

Use Python 3.10 or newer. Install PyTorch using its [official instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies. After cloning the repository, retrieve the two training archives tracked by Git LFS:

```bash
git lfs install
git lfs pull
python -m pip install -r requirements.txt
```

The released results were checked with Python 3.10.20, PyTorch 2.11.0, NumPy 2.2.6, SciPy 1.15.3, and scikit-image 0.25.2. Evaluation and inference can run on CPU; training is intended for a CUDA GPU.

## Quick start

Run the released x2 model on the first bundled Llewellyn test tile:

```bash
python demo.py --scale 2 --device cpu
```

The LR input and 128 x 128 SR output are written to `outputs/example_lr_x2.npy` and `outputs/example_hr_x2.npy`. Use `--scale 4` for the x4 model.

## Evaluation

Evaluate the 24 Llewellyn test pairs using the released checkpoints:

```bash
python evaluate.py --scale 2 --noise-sigma 0 --seed 1 --device cpu
python evaluate.py --scale 4 --noise-sigma 0 --seed 1 --device cpu
```

For noisy LR observations, set `--noise-sigma` to `0.5`, `1`, or `2` nT. The option also supplies the assumed noise level to FDNA-CEM. Use `--per-tile-csv outputs/scores.csv` to save individual tile scores. The following values were obtained on CUDA with the environment listed above:

| Scale | LR noise SD (nT) | RMSE (nT) | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| x2 | 0 | 0.204716 | 59.328798 | 0.999973 |
| x2 | 2 | 0.878265 | 45.236495 | 0.998770 |
| x4 | 0 | 1.884929 | 40.941640 | 0.998347 |
| x4 | 2 | 2.445715 | 37.139064 | 0.994698 |

### Llewellyn test-area examples

The images show local ROI reconstructions and absolute errors. Values in the panel titles are ROI RMSE, not the 24-tile averages in the table above.

**x2 reconstruction and absolute error**

![x2 Llewellyn ROI reconstructions and absolute errors](images/llewellyn_x2_roi.png)

**x4 reconstruction and absolute error**

![x4 Llewellyn ROI reconstructions and absolute errors](images/llewellyn_x4_roi.png)

## Training

Train each scale's backbone before its final adapter stage:

```bash
python train.py --scale 2 --stage backbone --device cuda
python train.py --scale 2 --stage final --device cuda
python train.py --scale 4 --stage backbone --device cuda
python train.py --scale 4 --stage final --device cuda
```

The stage lengths, losses, validation selection, and checkpoint paths are documented in [TRAINING.md](TRAINING.md). Dataset splits and the survey records are in [DATA.md](DATA.md).

## Predict on a grid

Provide a finite residual magnetic anomaly `.npy` grid in nT: 64 x 64 for x2 or 32 x 32 for x4. The output is a 128 x 128 grid in nT.

```bash
python predict.py --input my_lr.npy --output outputs/my_hr.npy --scale 2 --noise-sigma 0
```

Use `--noise-sigma` for the estimated LR noise standard deviation in nT, or `0` for clean input. See [USER_GUIDE.md](USER_GUIDE.md) for input and metric details.

## Tests and license

```bash
python -m unittest discover -s tests -v
```

The code is released under the [MIT License](LICENSE). The EDSR backbone derives from Sanghyun Son's [EDSR-PyTorch](https://github.com/sanghyun-son/EDSR-PyTorch); its MIT notice is preserved in `LICENSE`. Survey data sources and attribution are listed in [DATA.md](DATA.md).
