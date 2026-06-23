# FaBR Mainline

FaBR is a lightweight post-mask correction pipeline for improving an existing
segmentation mask instead of segmenting from the image alone. It was developed
for hard cases where a foundation or supervised provider already gives a useful
but imperfect mask, and the remaining errors are local: missing thin structures,
rough boundaries, or small foreground/background confusions.

This repository contains the paper mainline code only:

- provider-only patch proposal,
- structure-recovery branch,
- conservative-preservation branch,
- patch-voting reconstruction,
- local anchor-distance fusion.

The public benchmark used by the paper is available on Hugging Face:

[MitchelMi/fabr-precise157](https://huggingface.co/datasets/MitchelMi/fabr-precise157)

Weights and benchmark data are intentionally not stored in this GitHub
repository.

## Install

```bash
pip install -r requirements.txt
```

## Data

Download the benchmark from Hugging Face if you want to inspect the released
images, corrected masks, Labelme annotations, and SAM2 provider masks:

```bash
hf download MitchelMi/fabr-precise157 --repo-type dataset --local-dir data/fabr-precise157
```

The dataset repository is the clean public benchmark. This code repository is
kept small so that the training and inference logic is easy to read.

## Build Provider-Only Patches

```bash
export FABR_FULL_PACKAGE=/path/to/full_package
export FABR_PROVIDER_NAME=yolo_all_sam2_large
export FABR_PROVIDER_MASK_DIR=/path/to/provider_masks
export FABR_OUT_DIR=/path/to/provider_only_package
bash scripts/build_provider_only_package.sh
```

If the provider mask is already referenced by a column in the full-package
manifest, use `FABR_PROVIDER_MASK_KEY` instead of `FABR_PROVIDER_MASK_DIR`.

## Train

```bash
export FABR_MANIFEST=/path/to/patch_manifest.csv
export FABR_RUN_DIR=/path/to/fabr_run
bash scripts/train_mainline.sh
```

## Inference

```bash
export FABR_PATCH_ROOT=/path/to/provider_only_package/patch_package
export FABR_FULL_PACKAGE=/path/to/provider_only_package/full_package
export FABR_V23_CHECKPOINT=/path/to/v23/best.pt
export FABR_V24_CHECKPOINT=/path/to/v24/best.pt
export FABR_PROVIDER=yolo_all_sam2_large
export FABR_OUT_DIR=/path/to/output
bash scripts/infer_mainline.sh
```

Default inference uses image size `640`, add threshold `0.55`, remove threshold
`0.85`, and fusion radius `tau=4`.

## Repository Scope

This public repository is intentionally minimal. It does not include historical
experiment sweeps, generated masks, server logs, private paths, trained
checkpoints, or third-party model weights.
