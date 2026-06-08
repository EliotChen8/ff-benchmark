# FaceFusion Cross-Platform Latency Benchmark

Clone → setup → run. Measures per-model face swap frame generation latency across 7 architectures. Works on macOS (Apple Silicon), Windows (AMD / Intel / NVIDIA), and Linux.

## Quick start (any platform)

```bash
git clone --recurse-submodules https://github.com/EliotChen8/ff-benchmark.git
cd ff-benchmark

# macOS / Linux
bash setup.sh

# Windows (PowerShell or CMD)
setup.bat

# Activate env and run  (full hardware acceleration by default)
conda activate facefusion_bm
python run.py
```

Outputs land in `outputs/<test_name>/<mode>_<timestamp>/` — one MP4 per model plus a `run.log` and `results.json`.

---

## Platform-specific setup

### macOS — Apple Silicon (M-series)

```bash
# Prerequisites (if not already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install miniforge ffmpeg

bash setup.sh        # creates env, installs packages, applies CoreML patch
conda activate facefusion_bm
python run.py        # CoreML (Neural Engine + Metal) by default
```

### Windows — AMD / Intel GPU (DirectML)

> Works on **any Windows dGPU or iGPU** including AMD Radeon 780M, RX 6000/7000, Intel Arc, and NVIDIA cards — via DirectML (no CUDA install needed).

See the full **[Windows Step-by-Step Tutorial](#windows-step-by-step-tutorial)** below.

### Windows — NVIDIA CUDA

```bat
setup.bat --cuda
conda activate facefusion_bm
python run.py
```

### Linux — NVIDIA CUDA

```bash
bash setup.sh --cuda
conda activate facefusion_bm
python run.py
```

### Linux — AMD ROCm

```bash
bash setup.sh --rocm
conda activate facefusion_bm
python run.py
```

---

## CLI reference

```
python run.py                      # full acceleration (default)
python run.py --mode cpu           # CPU only
python run.py --mode full          # same as default, explicit
python run.py --interactive        # show hardware menu, choose mode
python run.py --test NAME          # use inputs/<Name>/ folder
python run.py --no-warmup          # skip warmup run
python run.py --list-providers     # print detected hardware and exit
```

---

## Models benchmarked

| Model | Architecture | Resolution |
|---|---|---|
| `blendswap_256` | BlendSwap | 256 px |
| `ghost_1_256` | Ghost v1 | 256 px |
| `hififace_unofficial_256` | HiFiFace | 256 px |
| `hyperswap_1c_256` | HyperSwap 1C | 256 px |
| `inswapper_128` | InsightFace InSwapper | 128 px |
| `simswap_256` | SimSwap | 256 px |
| `simswap_unofficial_512` | SimSwap unofficial | 512 px |

---

## Adding your own test

```
inputs/
└── my_test/
    ├── source.jpg    ← face source  (≥ 512 px, single clear face)
    └── target.mp4    ← target video (any resolution / fps)
```

```bash
python run.py --test my_test
```

---

## Output metrics

| Metric | Definition |
|---|---|
| `FF(s)` | FaceFusion-reported processing time — frame extraction + swap inference + merge. Excludes Python startup and model loading. |
| `ms/frame` | `FF(s) × 1000 ÷ total_frames` |
| `relFPS` | `total_frames ÷ wall_time` — effective throughput including all overhead |

---

## Hardware detection

`run.py` calls `onnxruntime.get_available_providers()` at startup and selects the fastest available backend automatically.

| Provider | Backend |
|---|---|
| `coreml` | Apple Neural Engine + Metal GPU (macOS) |
| `cuda` | NVIDIA CUDA |
| `tensorrt` | NVIDIA TensorRT (faster than cuda) |
| `rocm` | AMD ROCm (Linux) |
| `directml` | Microsoft DirectML — AMD / Intel / NVIDIA on Windows |
| `qnn` | Qualcomm Snapdragon NPU |
| `openvino` | Intel OpenVINO |
| `cpu` | CPU fallback (always available) |

---

## macOS CoreML note

Ghost and uniface models are automatically run on CPU even in `full` mode. This is due to an onnxruntime 1.24 regression that clears session metadata when `set_providers()` is called on CoreML sessions. `setup.sh` applies a patch (`patches/face_swapper_core_macos.py`) that pre-creates CPU sessions for those models, avoiding the crash. All other models use the Neural Engine.

---

## Windows Step-by-Step Tutorial

Tested on: **AMD Ryzen 7 8840 + Radeon 780M iGPU**, Windows 11.  
Hardware acceleration via **DirectML** (no CUDA, no ROCm — just the standard `onnxruntime` package).

### Step 1 — Install Git

1. Download: <https://git-scm.com/download/win>
2. Run the installer, accept defaults.
3. Verify: open **PowerShell** and run:
   ```powershell
   git --version
   ```

### Step 2 — Install Miniforge (conda)

1. Download `Miniforge3-Windows-x86_64.exe`:  
   <https://github.com/conda-forge/miniforge/releases/latest>
2. Run the installer.  
   ✅ Check **"Add Miniforge3 to my PATH"** (or use "Miniforge Prompt" app).
3. Verify (open a **new** PowerShell / Miniforge Prompt):
   ```powershell
   conda --version
   ```

### Step 3 — Install ffmpeg

1. Download `ffmpeg-release-essentials.zip`:  
   <https://www.gyan.dev/ffmpeg/builds/>
2. Extract, e.g. to `C:\ffmpeg\`
3. Add `C:\ffmpeg\bin` to your **PATH**:
   - Search → **"Edit environment variables"** → **Path** → **New** → `C:\ffmpeg\bin`
4. Verify (new PowerShell):
   ```powershell
   ffmpeg -version
   ```

### Step 4 — Clone the repo

Open **Miniforge Prompt** (or any terminal with git + conda in PATH):

```bat
cd %USERPROFILE%\Desktop
git clone --recurse-submodules https://github.com/EliotChen8/ff-benchmark.git
cd ff-benchmark
```

> `--recurse-submodules` is required — it clones FaceFusion at the correct pinned version.

### Step 5 — Run setup

```bat
setup.bat
```

This will:
- Create a conda environment `facefusion_bm` with Python 3.11
- Install `onnxruntime` (which includes **DirectML** on Windows — no extra install needed)
- Install all FaceFusion dependencies

Expected output (last few lines):
```
Setup complete!

Run the benchmark:
  conda activate facefusion_bm
  python run.py
```

### Step 6 — Run the benchmark

```bat
conda activate facefusion_bm
python run.py
```

`run.py` will:
1. Auto-detect `DmlExecutionProvider` (DirectML → Radeon 780M)
2. Run all 7 models with 1 warmup + 1 timed cycle each
3. Print a results table

Expected console output:
```
================================================================
  FaceFusion — Cross-Platform Face Swap Latency Benchmark
================================================================
  Platform : Windows 11 (AMD64)
  Mode     : [full] Microsoft DirectML  (AMD / Intel / NVIDIA on Windows) + CPU
  ...
  Model                            FF(s)   ms/frm  relFPS  Status
  ----------------------------------------------------------
  blendswap_256                    xx.xx    xx.xx    x.xx   ✅
  ghost_1_256                      xx.xx    xx.xx    x.xx   ✅
  ...
```

### Step 7 — Find outputs

```
ff-benchmark\
└── outputs\
    └── ol_tychen2female\
        └── full_20260607_123456\
            ├── run.log          ← full log with hardware info + per-model timing
            ├── results.json     ← machine-readable results
            ├── blendswap_256\output.mp4
            ├── ghost_1_256\output.mp4
            └── ...
```

### Optional — CPU-only run (for comparison)

```bat
python run.py --mode cpu
```

### Optional — verify detected hardware before running

```bat
python run.py --list-providers
```

Should show `[accel] Microsoft DirectML  (AMD / Intel / NVIDIA on Windows)` for the 780M.

### Troubleshooting (Windows)

| Problem | Fix |
|---|---|
| `git` not found | Restart terminal after installing Git |
| `conda` not found | Restart terminal, or use **Miniforge Prompt** app |
| `ffmpeg` not found | Re-check PATH, restart terminal |
| `git submodule` failed | Ensure you used `--recurse-submodules` when cloning |
| DirectML not detected | Ensure GPU driver is up to date (AMD Software → Check for updates) |
| `FAILED (rc=1)` on a model | Model weights need to download on first run — check internet connection |
