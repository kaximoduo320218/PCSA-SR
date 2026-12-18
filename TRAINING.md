# PCSA-SR training and checkpoints

Both scales use a 16-residual-block, 64-feature EDSR backbone with one input and one output channel. HR patches are 128 x 128 at 100 m grid spacing. Inputs and targets use the training-set Z-score statistics in [DATA.md](DATA.md).

Backbone training starts from random initialization: 200 epochs, batch size 32, Adam, initial learning rate 1e-4, multiplied by 0.5 at epochs 100 and 150. Loss: L1 + first-vertical-derivative (VD1) + 200 m upward-continuation, with a 16-pixel VD1 crop. VD1/upward-continuation weights are 0.02/0.03 for x2 and 0.05/0.02 for x4.

The x2 final stage trains a gated 1 x 1 pointwise adapter before upsampling with the backbone frozen: 70 epochs, batch size 32, initial learning rate 1e-5, L1 loss, and learning-rate decays at epochs 30 and 50. The x4 final stage trains eight adaptive local-gate, 11-pixel effective-kernel attention blocks at two-residual-block intervals with the backbone frozen: 150 epochs, initial learning rate 1e-5, L1 + VD1 (0.05) + upward-continuation (0.01) losses, and decay at epoch 100. Best checkpoints use Dawson validation RMSE. FDNA-CEM is constructed at inference from the bicubic operator and assumed LR noise SD.

The released parameter dictionaries are `weights/x2.pt` and `weights/x4.pt`. Their best validation RMSE checkpoints occurred at epochs 66 and 88, respectively.

Training LR pairs receive Gaussian noise with standard deviation sampled uniformly from 0.5 to 2.0 nT; Dawson validation remains clean. The best stage weights are saved to `outputs/training/x{scale}/{stage}/best.pt`; `last.ckpt` contains the state used by `--resume`. See [README.md](README.md) for commands.
