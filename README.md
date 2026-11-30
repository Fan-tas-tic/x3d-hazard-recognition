# X3D-S recognition of debris flows and flash floods

[English](README.md) | [简体中文](README_zh.md)

Code and trained model weights accompanying **Recognition of debris flows and flash floods in multi-source videos for rapid hazard monitoring**.

This repository provides X3D-S training, clip-level evaluation and continuous-video inference code, two trained checkpoints, training and inference settings, and source links for video cases. Original study videos and full dataset source/split manifests are not included. Training and evaluation commands require user-supplied data and CSV manifests.

## Contents

- `scripts/train_x3d_s.py`: training and site fine-tuning.
- `scripts/check_dataloader.py`: video loading, frame sampling and a loader check.
- `scripts/model.py`: MMAction2 X3D-S model and checkpoint loading.
- `scripts/common.py`: shared classification metrics and utilities.
- `scripts/evaluate.py`: clip-level evaluation on a supplied manifest.
- `scripts/infer.py`: continuous-video inference, causal EWMA and hazard-gated labels; writes CSV, not figures.
- `configs/`: training settings and continuous-inference reference settings.
- `weights/`: main and Jiangjia Ravine site-adapted checkpoints, their checksums and the model-weight license.
- `data/templates/video_list_template.csv`: header-only template for user-supplied video lists.
- `data/video_cases/video_case_metadata.csv`: six front-approach cases, four challenging cases and two normal-stream controls, with local-source time ranges and source-page status.

The scripts export numerical results; figure-generation scripts are not included.

## Environment

Local compatibility-check environment: Python 3.8.20, PyTorch 1.13.1+cu117, torchvision 0.14.1+cu117, MMCV 2.1.0, MMEngine 0.10.7, MMAction2 1.2.0, Decord 0.6.0 and NumPy 1.24.4. `requirements.txt` records package versions; it does not select a CUDA installer or an MMCV binary. Install matching PyTorch/CUDA and MMCV before installing MMAction2 dependencies. See the [official MMAction2 installation instructions](https://mmaction2.readthedocs.io/en/latest/get_started/installation.html).

The checkpoints use the MMAction2 implementation of X3D-S.

## Continuous-video inference

Run from the repository root:

```bash
python scripts/infer.py --video /path/to/clip.mp4 --checkpoint weights/x3d_s_main.pth --output outputs/response.csv --window-sec 2 --stride-sec 1 --num-frames 16 --image-size 224 --alpha 0.4 --threshold 0.5
```

For the site-adapted Jiangjia Ravine responses, use `weights/x3d_s_jiangjia_ravine.pth` instead. `--device cpu` is supported; the default uses CUDA when available. Running inference does not require retraining or a dataset split CSV.

Class order is `debris_flow` (0), `flood` (1; flash flood), and `normal` (2). Each complete 2 s window contains 16 uniformly sampled frames and advances by 1 s. Input is RGB, resized to 224 x 224 using bilinear interpolation. RGB normalization uses mean 114.75 and standard deviation 57.38 on the 0-255 scale.

The class probabilities are causally EWMA-smoothed with alpha 0.4, initialized from the first window. The event response is the sum of the smoothed debris-flow and flash-flood probabilities. A window is normal below 0.5; otherwise it receives the larger smoothed hazard-class probability's label (ties: debris flow). The CSV contains raw class probabilities, raw hazard probability, smoothed event response and the gated label. This implements the numerical post-processing, without drawing curves or classification strips.

Times are window ends: the first complete window ends at 2 s. Threshold times are not interpolated. For comparison with a particular recording, the same video version, crop, playback speed and extraction origin are needed. Separate files are processed independently; segment joins, clock-time alignment and selected frames are not handled by this single-file command. The 0.5 level is the manuscript reference level, not a site-calibrated alert threshold.

## CSV schema for user-supplied data

Use the header in `data/templates/video_list_template.csv` and supply your own rows:

| Column | Meaning |
|---|---|
| video_id | Your clip identifier |
| parent_video_id | Your source identifier, returned with loader batches |
| event_type | `debris_flow` (debris flow), `flood` (flash flood), or `normal` (normal stream) |
| clip_path | Absolute path, or path relative to your video root |

Use separate CSV files for training, validation and test data. For relative clip paths, pass `--video-root` or set `X3D_VIDEO_ROOT` (PowerShell: `$env:X3D_VIDEO_ROOT = "D:/videos"`). The command-line argument takes precedence. The CSV files specify the membership of each subset. The template contains the required column names, without study records.

## Clip-level evaluation

```bash
python scripts/evaluate.py --csv /path/to/your_test.csv --video-root /path/to/videos --checkpoint weights/x3d_s_main.pth --output outputs/metrics.json
```

Evaluation uses one centered 2 s window per clip and the largest raw class probability. Continuous-video labels use the smoothed hazard gate described above.

## Training and site adaptation

For main-model training, obtain the original MMAction2 Kinetics-400 initialization checkpoint separately: `x3d_s_13x6x1_facebook-kinetics400-rgb_20201027-623825a0.pth`. The trainer requires CUDA. To fine-tune, pass the complete main-model checkpoint as `--init-checkpoint`.

```bash
python scripts/train_x3d_s.py --train-csv /path/to/your_train.csv --val-csv /path/to/your_val.csv --test-csv /path/to/your_test.csv --video-root /path/to/videos --pretrained /path/to/kinetics400.pth --epochs 20 --batch-size 8 --num-workers 0
python scripts/train_x3d_s.py --train-csv /path/to/your_site_train.csv --val-csv /path/to/your_site_val.csv --test-csv /path/to/your_test.csv --video-root /path/to/videos --init-checkpoint weights/x3d_s_main.pth --epochs 8 --batch-size 8 --num-workers 0
```

The two commands write to `outputs/main/` and `outputs/jiangjia_ravine/`, respectively. Use `--output-dir` to choose a directory for another run. Individual output paths can still be overridden.

Training settings are recorded in `configs/training_main.json` and `configs/training_jiangjia_ravine.json`. The JSONs record the study settings. The scripts take arguments from the command line. The examples use `--num-workers 0` for a simple local setup. The study configurations record 8 workers. Defaults retain the original fixed seeded per-clip training window, class-balanced sampler, unweighted cross-entropy, AdamW, head/backbone learning rates 1e-4/1e-5 and weight decay 1e-4. The supplied main checkpoint was selected at epoch 15; the site-adapted checkpoint at epoch 7. The loader check also requires your own CSV:

```bash
python scripts/check_dataloader.py --csv /path/to/your_train.csv --video-root /path/to/videos --split train --max-batches 1
```

## Video cases

Source information and local-source extraction ranges for the 12 video cases are provided in [Video cases and source information](data/video_cases/VIDEO_CASES.md) and `data/video_cases/video_case_metadata.csv`. These are the six front-approach cases, four challenging flash-flood cases and two normal-stream controls shown in the manuscript.

## Dependencies and acknowledgements

The implementation uses [MMAction2](https://github.com/open-mmlab/mmaction2), [MMCV](https://github.com/open-mmlab/mmcv), [MMEngine](https://github.com/open-mmlab/mmengine), PyTorch and Decord. X3D-S was initialized with the MMAction2 Kinetics-400 checkpoint `x3d_s_13x6x1_facebook-kinetics400-rgb_20201027-623825a0.pth`, available through the [MMAction2 X3D model documentation](https://github.com/open-mmlab/mmaction2/tree/v1.2.0/configs/recognition/x3d). The pretrained initialization checkpoint and framework source code are not bundled in this repository.

Third-party video files are not redistributed; their source references are listed with the video cases. Upstream components remain subject to their respective licenses.

## Citation

Please cite the accompanying manuscript using the author list and title in [CITATION.cff](CITATION.cff).

## License

- **Project scripts:** The Python scripts in `scripts/` are available under the [PolyForm Noncommercial License 1.0.0](scripts/LICENSE).
- **Model weights:** `weights/x3d_s_main.pth` and `weights/x3d_s_jiangjia_ravine.pth` are available under [CC BY-NC 4.0](weights/LICENSE).
- **External dependencies and materials:** [MMAction2](https://github.com/open-mmlab/mmaction2/blob/v1.2.0/LICENSE) is an external dependency released under Apache-2.0. Other dependencies, the upstream pretrained checkpoint, and third-party videos retain their respective terms.
