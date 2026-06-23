set -euo pipefail
: "${FABR_FULL_PACKAGE:?Set FABR_FULL_PACKAGE to the local full-image package directory.}"
: "${FABR_PROVIDER_NAME:?Set FABR_PROVIDER_NAME to the provider name.}"
: "${FABR_OUT_DIR:?Set FABR_OUT_DIR to the local output directory.}"
FABR_PYTHON="${FABR_PYTHON:-python3}"
FABR_SRC="${FABR_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src}"
FABR_SPLITS="${FABR_SPLITS:-val_random31,test_random31}"
if [[ -n "${FABR_PROVIDER_MASK_DIR:-}" ]]; then
  PYTHONPATH="${FABR_SRC}:${PYTHONPATH:-}" "${FABR_PYTHON}" -m fabr.build_provider_only_patch_package     --full-package "${FABR_FULL_PACKAGE}"     --provider-mask-dir "${FABR_PROVIDER_MASK_DIR}"     --provider-name "${FABR_PROVIDER_NAME}"     --point-source provider     --splits "${FABR_SPLITS}"     --gap-limit 1     --boundary-limit 1     --edge-limit 2     --bbox-grid 2     --image-grid 1     --stable-count 1     --dedup-cell 128     --out "${FABR_OUT_DIR}"
else
  : "${FABR_PROVIDER_MASK_KEY:?Set FABR_PROVIDER_MASK_KEY when FABR_PROVIDER_MASK_DIR is not used.}"
  PYTHONPATH="${FABR_SRC}:${PYTHONPATH:-}" "${FABR_PYTHON}" -m fabr.build_provider_only_patch_package     --full-package "${FABR_FULL_PACKAGE}"     --provider-mask-key "${FABR_PROVIDER_MASK_KEY}"     --provider-name "${FABR_PROVIDER_NAME}"     --point-source provider     --splits "${FABR_SPLITS}"     --gap-limit 1     --boundary-limit 1     --edge-limit 2     --bbox-grid 2     --image-grid 1     --stable-count 1     --dedup-cell 128     --out "${FABR_OUT_DIR}"
fi
