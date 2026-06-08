#!/usr/bin/env bash
# FaceFusion Benchmark — macOS / Linux Setup
# ==========================================
# Usage:
#   bash setup.sh              # standard (CoreML on macOS, CPU on Linux)
#   bash setup.sh --cuda       # NVIDIA GPU (Linux/Windows WSL)
#   bash setup.sh --rocm       # AMD ROCm  (Linux)

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="facefusion_bm"
PYTHON_VER="3.11"
OS="$(uname -s)"

# ── onnxruntime variant ───────────────────────────────────────────────────────
case "$1" in
    --cuda) ORT_PKG="onnxruntime-gpu==1.24.4"
            echo ">>> NVIDIA CUDA mode" ;;
    --rocm) ORT_PKG="onnxruntime-rocm==1.22.2.post1"
            echo ">>> AMD ROCm mode" ;;
    "")     ORT_PKG="onnxruntime==1.24.4"
            [[ "$OS" == "Darwin" ]] && echo ">>> macOS — CoreML included in onnxruntime" \
                                    || echo ">>> Linux CPU-only (use --cuda / --rocm for GPU)" ;;
    *)      echo "Usage: bash setup.sh [--cuda | --rocm]"; exit 1 ;;
esac

# ── Find conda ────────────────────────────────────────────────────────────────
CONDA_CMD="${CONDA_EXE:-}"
if [[ -z "$CONDA_CMD" ]]; then
    for p in \
        "$(command -v conda 2>/dev/null)" \
        "/opt/homebrew/Caskroom/miniforge/base/bin/conda" \
        "$HOME/miniforge3/bin/conda" \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/anaconda3/bin/conda"; do
        [[ -x "$p" ]] && { CONDA_CMD="$p"; break; }
    done
fi
[[ -z "$CONDA_CMD" ]] && {
    echo "ERROR: conda not found. Install Miniforge: https://github.com/conda-forge/miniforge"
    exit 1
}
echo ">>> conda: $CONDA_CMD"

# ── ffmpeg ────────────────────────────────────────────────────────────────────
if ! command -v ffmpeg &>/dev/null; then
    if [[ "$OS" == "Darwin" ]] && command -v brew &>/dev/null; then
        echo ">>> Installing ffmpeg via Homebrew..."
        brew install ffmpeg
    else
        echo "WARNING: ffmpeg not found. Install: apt install ffmpeg  or  conda install -n $ENV_NAME ffmpeg"
    fi
fi

# ── FaceFusion submodule ──────────────────────────────────────────────────────
echo ">>> Initialising FaceFusion submodule..."
git -C "$SCRIPT_DIR" submodule update --init --recursive

# ── Conda environment ─────────────────────────────────────────────────────────
if "$CONDA_CMD" env list | grep -q "^${ENV_NAME} "; then
    echo ">>> Environment '${ENV_NAME}' already exists — skipping creation."
else
    echo ">>> Creating conda environment '${ENV_NAME}' (Python ${PYTHON_VER})..."
    "$CONDA_CMD" create -n "$ENV_NAME" python="$PYTHON_VER" -y
fi

# ── Python packages ───────────────────────────────────────────────────────────
echo ">>> Installing Python dependencies..."
"$CONDA_CMD" run -n "$ENV_NAME" pip install --upgrade pip
"$CONDA_CMD" run -n "$ENV_NAME" pip install \
    "gradio-rangeslider==0.0.8" \
    "gradio==5.44.1" \
    "numpy==2.2.1" \
    "onnx==1.21.0" \
    "$ORT_PKG" \
    "opencv-python==4.13.0.92" \
    "tqdm==4.67.3" \
    "scipy==1.17.1"

# ── Apply macOS CoreML patch ──────────────────────────────────────────────────
if [[ "$OS" == "Darwin" ]]; then
    PATCH_SRC="$SCRIPT_DIR/patches/face_swapper_core_macos.py"
    PATCH_DST="$SCRIPT_DIR/facefusion/facefusion/processors/modules/face_swapper/core.py"
    if [[ -f "$PATCH_SRC" && -f "$PATCH_DST" ]]; then
        echo ">>> Applying macOS CoreML patch..."
        cp "$PATCH_SRC" "$PATCH_DST"
        echo "    Patched: $PATCH_DST"
    fi
fi

echo ""
echo "✓ Setup complete!"
echo ""
echo "Run the benchmark:"
echo "  conda activate ${ENV_NAME}"
echo "  python run.py                  # full acceleration (default)"
echo "  python run.py --mode cpu       # CPU only"
echo "  python run.py --list-providers # show detected hardware"
