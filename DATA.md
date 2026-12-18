# PCSA-SR data

| Paper split | Region | x2 file | x4 file | Paired tiles |
|---|---|---|---|---:|
| Training | Wolf Lake, Marsh Lake, Nisling River, Frances Lake | `train_x2.npz` | `train_x4.npz` | 4,185 |
| Validation | Dawson | `val_x2.npz` | `val_x4.npz` | 41 |
| Test | Llewellyn | `llewellyn24_x2.npz` | `llewellyn24_x4.npz` | 24 |

## Survey sources

The paired tiles use Yukon Geological Survey residual-total-magnetic-field grids. Each linked record lists **Open Government Licence - Yukon**.

| Split | Region | Official survey record |
|---|---|---|
| Training | Wolf Lake | [Wolf Lake, parts of NTS 105B (south half) and 105C (south half)](https://open.yukon.ca/information/residual-total-magnetic-field-aeromagnetic-survey-of-the-wolf-lake-area-yukon-part-of-nts-105b--1) |
| Training | Marsh Lake | [Marsh Lake, part of NTS 105E/South](https://open.yukon.ca/information/residual-total-magnetic-field-aeromagnetic-survey-of-the-marsh-lake-area-yukon-part-of-nts-105e) |
| Training | Nisling River | [Nisling River, NTS 115 J/5, 6](https://open.yukon.ca/information/residual-total-magnetic-field-aeromagnetic-survey-of-the-nisling-river-area-nts-115-j-5-6-yukon) |
| Training | Frances Lake | [Frances Lake, NTS 105-A/10 and parts of 105-A/6, 7, 9, 11](https://open.yukon.ca/information/residual-total-magnetic-field-aeromagnetic-survey-of-the-frances-lake-area-yukon-nts-105-a-1-11) |
| Validation | Dawson | [Dawson, NTS 116B/4, 5 and 116C/1, 2, 7, 8](https://open.yukon.ca/information/residual-total-magnetic-field-aeromagnetic-survey-of-the-dawson-area-nts-116b-4-5-116c-1-2-7-8) |
| Test | Llewellyn | [Llewellyn area](https://open.yukon.ca/information/residual-total-magnetic-field-aeromagnetic-survey-of-the-llewellyn-area) |

Licence: [Open Government Licence - Yukon](https://yukon.ca/en/your-government/open-government/open-government-licence-yukon). Attribution:

> Contains information licensed under the Open Government Licence - Yukon.

## Pairs and normalization

Each NPZ contains `hr` and `lr` in nT: 128 x 128 HR tiles and 64 x 64 (x2) or 32 x 32 (x4) LR tiles. Dawson is the validation split; Llewellyn contains 24 non-overlapping test pairs.

Use the training statistics, `mean = -74.12433907498325 nT` and `std = 157.13791711856817 nT`, for every split and scale. The Dawson archives contain Dawson-specific embedded statistics; evaluation uses the training statistics.

The test NPZs include `patch_id`, `mean`, and `std`; tile indices and coordinates are in `llewellyn24_tiles.csv`.

The Llewellyn source is the gridded CSV `OF2017-61-62_grd.csv` (columns `X`, `Y`, `resmag`), Yukon Geological Survey Open File 2017-61 / Geological Survey of Canada Open File 8289.

The 100 m grid was reconstructed from coordinates. Complete 128 x 128 HR tiles were extracted on a 64-pixel candidate stride, northing <= 6,636,400 m; the 24 non-overlapping IDs in `llewellyn24_tiles.csv` were retained. LR tiles were computed with `scipy.ndimage.zoom(hr_tile, zoom=1/scale, order=3)`.

