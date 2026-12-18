# PCSA-SR evaluation metrics

`evaluate.py` defaults to the 24 Llewellyn test pairs. `--data` accepts another NPZ containing `lr`, `hr`, `patch_id`, `mean`, and `std`. Scores are arithmetic means over tiles. RMSE is in nT; PSNR uses Z-score normalized values with `MAX = 1`; SSIM uses each reference tile's valid-region data range. All metrics crop `scale + 6` HR pixels from each border.

For `--noise-sigma > 0`, Gaussian LR noise is generated in nT with NumPy's `default_rng(seed + patch_id + 100000 * scale)` per tile, and the same noise standard deviation is passed to FDNA-CEM.
