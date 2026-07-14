# FaBR Mainline

FaBR is a lightweight post-mask correction framework for refining an existing
segmentation mask. It targets local errors such as omitted thin structures,
rough boundaries, and small foreground/background confusions while preserving
reliable provider regions.

## Core Components

The repository contains the paper mainline implementation of:

- provider-only patch proposal;
- 17-channel structural cue encoding;
- provider-conditioned structure-recovery branch;
- conservative-preservation branch;
- asymmetric residual correction losses;
- provider-initialized patch voting;
- anchor-constrained local fusion.

The main source files are:

- `src/fabr/build_provider_only_patch_package.py` for patch proposal;
- `src/fabr/dataset_patch_v2_2.py` and
  `src/fabr/dataset_patch_v2_3_provider.py` for structural cue encoding;
- `src/fabr/model.py` for the Swin-UNet and TransUNet correction branches;
- `src/fabr/losses_v2_2.py` and `src/fabr/losses_v2_4.py` for residual
  composition and branch objectives;
- `src/fabr/reconstruct_patch_refiner_full_images.py` for patch voting;
- `src/fabr/fuse_v23_v24_full_masks.py` for anchor-constrained fusion.

## Public Dataset

FaBR-Precise157 is available from Hugging Face:

[MitchelMi/fabr-precise157](https://huggingface.co/datasets/MitchelMi/fabr-precise157)

The dataset repository provides the released RGB images, corrected masks,
Labelme annotations, SAM2 provider masks, metadata, and fixed splits.

```bash
hf download MitchelMi/fabr-precise157 --repo-type dataset --local-dir data/fabr-precise157
```

## Dependencies

```bash
pip install -r requirements.txt
```
