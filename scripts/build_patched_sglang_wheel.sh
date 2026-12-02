#!/usr/bin/env bash
# Build a deterministic, pinned wheel of upstream SGLang v0.5.23 with the
# GaudiRT OOT portability patch applied in a clean temporary workspace
# (zero mutation of the source checkout).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SGLANG_SRC=""
OUT_DIR=""
PATCH_FILE="${REPO_ROOT}/patches/sglang-v0.5.23-oot-portability.patch"
PYTHON_BIN="${PYTHON:-python3}"

usage() {
    cat <<'EOF'
Usage: build_patched_sglang_wheel.sh --sglang-src <dir> --out-dir <dir> [--patch <file>] [--python <exe>]

Options:
  --sglang-src <dir>   Path to clean upstream sglang v0.5.23 source checkout.
  --out-dir <dir>      Output directory for the built wheel and SHA256SUMS.
  --patch <file>       Optional override for the patch file
                       (default: patches/sglang-v0.5.23-oot-portability.patch).
  --python <exe>       Python interpreter to invoke pip wheel with (default: python3).
  -h, --help           Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sglang-src)
            [[ $# -ge 2 ]] || { echo "ERROR: --sglang-src requires a value" >&2; exit 2; }
            SGLANG_SRC="$2"
            shift 2
            ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }
            OUT_DIR="$2"
            shift 2
            ;;
        --patch)
            [[ $# -ge 2 ]] || { echo "ERROR: --patch requires a value" >&2; exit 2; }
            PATCH_FILE="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "ERROR: --python requires a value" >&2; exit 2; }
            PYTHON_BIN="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${SGLANG_SRC}" || -z "${OUT_DIR}" ]]; then
    echo "ERROR: --sglang-src and --out-dir are required" >&2
    usage >&2
    exit 2
fi

if [[ ! -d "${SGLANG_SRC}" ]]; then
    echo "ERROR: --sglang-src directory does not exist: ${SGLANG_SRC}" >&2
    exit 1
fi
if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "ERROR: patch file does not exist: ${PATCH_FILE}" >&2
    exit 1
fi
command -v patch >/dev/null 2>&1 || { echo "ERROR: 'patch' command not found" >&2; exit 1; }
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || { echo "ERROR: python not found: ${PYTHON_BIN}" >&2; exit 1; }

SGLANG_SRC="$(cd "${SGLANG_SRC}" && pwd)"
PATCH_FILE="$(cd "$(dirname "${PATCH_FILE}")" && pwd)/$(basename "${PATCH_FILE}")"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sglang-patched-wheel.XXXXXX")"
cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

STAGING_SRC="${WORK_DIR}/sglang"
mkdir -p "${STAGING_SRC}"

# Copy source tree cleanly without mutating the original checkout and without VCS/build debris.
tar -C "${SGLANG_SRC}" \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='build' \
    --exclude='dist' \
    --exclude='*.egg-info' \
    -cf - . | tar -C "${STAGING_SRC}" -xf -

echo "[build_patched_sglang_wheel] Applying patch: $(basename "${PATCH_FILE}")"
patch -p1 --batch --forward -d "${STAGING_SRC}" < "${PATCH_FILE}"

if [[ -f "${STAGING_SRC}/python/pyproject.toml" ]]; then
    PKG_DIR="${STAGING_SRC}/python"
elif [[ -f "${STAGING_SRC}/pyproject.toml" ]]; then
    PKG_DIR="${STAGING_SRC}"
else
    echo "ERROR: could not locate pyproject.toml in ${STAGING_SRC} or ${STAGING_SRC}/python" >&2
    exit 1
fi

# Pin SOURCE_DATE_EPOCH for reproducible wheel zip timestamps.
if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
    SOURCE_DATE_EPOCH="$(stat -c %Y "${PATCH_FILE}")"
    export SOURCE_DATE_EPOCH
fi

WHEEL_STAGE="${WORK_DIR}/wheelhouse"
mkdir -p "${WHEEL_STAGE}"

echo "[build_patched_sglang_wheel] Building wheel from ${PKG_DIR} (SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH})"
"${PYTHON_BIN}" -m pip wheel --no-deps --no-build-isolation --wheel-dir "${WHEEL_STAGE}" "${PKG_DIR}"

shopt -s nullglob
WHEELS=("${WHEEL_STAGE}"/*.whl)
if [[ ${#WHEELS[@]} -eq 0 ]]; then
    echo "ERROR: pip wheel produced no .whl artifact" >&2
    exit 1
fi

for whl in "${WHEELS[@]}"; do
    cp -f "${whl}" "${OUT_DIR}/"
done

(
    cd "${OUT_DIR}"
    sha256sum ./*.whl | sed 's| \./| |' > SHA256SUMS
)

echo "[build_patched_sglang_wheel] Built artifacts in ${OUT_DIR}:"
cat "${OUT_DIR}/SHA256SUMS"
