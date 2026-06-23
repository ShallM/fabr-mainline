set -euo pipefail
: "${FABR_MANIFEST:?Set FABR_MANIFEST to the local patch manifest CSV.}"
: "${FABR_RUN_DIR:?Set FABR_RUN_DIR to the local output directory for branch checkpoints.}"
FABR_PYTHON="${FABR_PYTHON:-python3}"
FABR_SRC="${FABR_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src}"
FABR_EPOCHS="${FABR_EPOCHS:-32}"
FABR_BATCH_SIZE="${FABR_BATCH_SIZE:-4}"
FABR_NUM_WORKERS="${FABR_NUM_WORKERS:-8}"
FABR_IMAGE_SIZE="${FABR_IMAGE_SIZE:-640}"
FABR_BASE_CHANNELS="${FABR_BASE_CHANNELS:-48}"
FABR_GPU="${FABR_GPU:-0}"
mkdir -p "${FABR_RUN_DIR}"
PYTHONPATH="${FABR_SRC}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${FABR_GPU}" "${FABR_PYTHON}" -m fabr.train_patch_v2_3_provider   --manifest "${FABR_MANIFEST}"   --out "${FABR_RUN_DIR}/v23"   --epochs "${FABR_EPOCHS}"   --batch-size "${FABR_BATCH_SIZE}"   --num-workers "${FABR_NUM_WORKERS}"   --image-size "${FABR_IMAGE_SIZE}"   --base-channels "${FABR_BASE_CHANNELS}"   --model-variant swin_unet_input_se   --fn-region-weight 0.15   --fp-region-weight 0.10   --lr 2.4e-4   --amp
PYTHONPATH="${FABR_SRC}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${FABR_GPU}" "${FABR_PYTHON}" -m fabr.train_patch_v2_4_conservative   --manifest "${FABR_MANIFEST}"   --out "${FABR_RUN_DIR}/v24"   --epochs "${FABR_EPOCHS}"   --batch-size "${FABR_BATCH_SIZE}"   --num-workers "${FABR_NUM_WORKERS}"   --image-size "${FABR_IMAGE_SIZE}"   --base-channels "${FABR_BASE_CHANNELS}"   --model-variant transunet_input_se   --fn-region-weight 0.15   --fp-region-weight 0.10   --lr 2.0e-4
