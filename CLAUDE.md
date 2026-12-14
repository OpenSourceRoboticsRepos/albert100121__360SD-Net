# CLAUDE.md

## What this is

360SD-Net (ICRA 2020): stereo depth estimation for a top-bottom pair of 360-degree
equirectangular cameras. A PSMNet-style network with (1) a two-branch feature extractor
that also takes the polar angle of every pixel, (2) an ASPP module, and (3) a learnable
cost volume (LCV) built by a learnable vertical shifting filter, followed by a 3D
encoder-decoder that regresses angular disparity (degrees, 1/3-degree steps, maxdisp 68).
Disparity converts to depth with the camera baseline (0.2 m), see `utils/disp2de.py`.

## Layout

- `main.py`: training (MP3D, or SF3D with `--SF3D` fine-tuned from MP3D epoch 50); needs the
  MP3D/SF3D datasets, which are distributed only on request (Google Form in the README).
- `testing.py`: inference; writes one `.npy` disparity map per `image_up/*.png`.
- `models/LCV_ours_sub3.py` (network, LCV), `models/sub_ASPP.py` (feature extractor + ASPP).
- `dataloader/`: file lists and ImageNet normalisation (`preprocess.py`).
- `checkpoints/{MP3D,SF3D,Realworld}_checkpoint/checkpoint.tar`: released weights (5.3 M params).
- `data/inference/{MP3D,SF3D}`: 3 + 3 synthetic samples with ground-truth disparity (`disp_up`).
- `data/realworld`: 3 real top-bottom pairs (no ground truth).

## Original environment

Python 2.7, PyTorch 0.4.0, torchvision 0.2.1, CUDA 9.0 (`conda_env/requirement.txt`).
Code is GPU-only (`.cuda()` hard-coded). Training needs ~32 GB VRAM per the README.

## Docker (replication)

```
docker build -t osrr/albert100121__360sd-net:demo .
docker run --rm --gpus all osrr/albert100121__360sd-net:demo
```

The image is `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`. Porting fixes, none of which
edit tracked files in the repo:

- `PYTHONPATH=models` for the Python 2 implicit import `from sub_ASPP import ...`.
- The Dockerfile seds `self.maxdisp / 4 * 3` to `//` in the image copy (Python 2 integer division).
- `docker/demo/compat.py` restores old behaviour the checkpoints rely on: torchvision 0.2.1
  `Normalize` touched only the first 3 of the 4 input channels (RGB + polar angle);
  PyTorch 0.4.0 trilinear `F.upsample` used `align_corners=True`; `numpy.lib.pad` alias.

`docker/demo/run_demo.sh` runs `docker/demo/eval_bundled.py` (released MP3D/SF3D checkpoints on the
bundled samples with disparity/depth MAE/RMSE, with and without `align_corners`; Realworld
checkpoint on `data/realworld`) and then upstream `testing.py` through `docker/demo/run_testing.py`.
It prints `[demo] RESULT: PASS|FAIL`. Outputs go to `$OUTPUT_DIR` (default: a temp dir).
