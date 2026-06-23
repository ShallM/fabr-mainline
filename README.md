# FaBR Mainline

FaBR is a post-mask correction pipeline for refining provider masks. This
repository contains only the paper mainline code: provider-only patch proposal,
the v23 structure-recovery branch, the v24 conservative-preservation branch,
patch-voting reconstruction, and final local anchor-distance fusion.

Weights and benchmark data are not included in this repository.

## Install

```bash
pip install -r requirements.txt
```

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
