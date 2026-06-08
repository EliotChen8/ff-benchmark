@echo off
REM FaceFusion Benchmark — Windows Setup
REM =====================================
REM Usage:
REM   setup.bat           standard (DirectML — works for AMD/Intel/NVIDIA on Windows)
REM   setup.bat --cuda    NVIDIA with CUDA (onnxruntime-gpu)
REM
REM After setup:
REM   conda activate facefusion_bm
REM   python run.py

setlocal enabledelayedexpansion
set ENV_NAME=facefusion_bm
set PYTHON_VER=3.11

set ORT_PKG=onnxruntime==1.24.4
if "%1"=="--cuda" (
    set ORT_PKG=onnxruntime-gpu==1.24.4
    echo ^>^>^> NVIDIA CUDA mode
) else (
    echo ^>^>^> Standard mode — DirectML included in onnxruntime for Windows GPU
)

REM ── Find conda ────────────────────────────────────────────────────────────────
where conda >nul 2>&1
if %errorlevel% equ 0 (
    set CONDA_CMD=conda
    goto :found_conda
)
for %%p in (
    "%USERPROFILE%\miniforge3\Scripts\conda.exe"
    "%USERPROFILE%\Miniforge3\Scripts\conda.exe"
    "%USERPROFILE%\miniconda3\Scripts\conda.exe"
    "%USERPROFILE%\Miniconda3\Scripts\conda.exe"
    "%USERPROFILE%\anaconda3\Scripts\conda.exe"
    "C:\ProgramData\miniforge3\Scripts\conda.exe"
    "C:\ProgramData\Miniforge3\Scripts\conda.exe"
    "C:\ProgramData\miniconda3\Scripts\conda.exe"
) do (
    if exist %%p ( set CONDA_CMD=%%p & goto :found_conda )
)
echo ERROR: conda not found.
echo Install Miniforge from: https://github.com/conda-forge/miniforge/releases/latest
echo   Download: Miniforge3-Windows-x86_64.exe
exit /b 1
:found_conda
echo ^>^>^> conda: !CONDA_CMD!

REM ── Check ffmpeg ──────────────────────────────────────────────────────────────
where ffmpeg >nul 2>&1
if %errorlevel% neq 0 (
    echo WARNING: ffmpeg not found.
    echo   Download: https://www.gyan.dev/ffmpeg/builds/  ^(ffmpeg-release-essentials.zip^)
    echo   Extract and add the bin\ folder to your PATH.
    echo   Then re-run this script.
    echo.
    pause
)

REM ── FaceFusion submodule ──────────────────────────────────────────────────────
echo ^>^>^> Initialising FaceFusion submodule...
git submodule update --init --recursive
if %errorlevel% neq 0 (
    echo ERROR: git submodule init failed. Make sure git is installed.
    exit /b 1
)

REM ── Conda environment ─────────────────────────────────────────────────────────
!CONDA_CMD! env list | findstr /B "%ENV_NAME% " >nul 2>&1
if %errorlevel% equ 0 (
    echo ^>^>^> Environment '%ENV_NAME%' already exists — skipping creation.
) else (
    echo ^>^>^> Creating conda environment '%ENV_NAME%' ^(Python %PYTHON_VER%^)...
    !CONDA_CMD! create -n %ENV_NAME% python=%PYTHON_VER% -y
    if !errorlevel! neq 0 ( echo ERROR: conda create failed. & exit /b 1 )
)

REM ── Python packages ───────────────────────────────────────────────────────────
echo ^>^>^> Installing Python dependencies...
!CONDA_CMD! run -n %ENV_NAME% pip install --upgrade pip
!CONDA_CMD! run -n %ENV_NAME% pip install ^
    "gradio-rangeslider==0.0.8" ^
    "gradio==5.44.1" ^
    "numpy==2.2.1" ^
    "onnx==1.21.0" ^
    "%ORT_PKG%" ^
    "opencv-python==4.13.0.92" ^
    "tqdm==4.67.3" ^
    "scipy==1.17.1"
if %errorlevel% neq 0 ( echo ERROR: pip install failed. & exit /b 1 )

echo.
echo Setup complete!
echo.
echo Run the benchmark:
echo   conda activate %ENV_NAME%
echo   python run.py                   ^(full acceleration, default^)
echo   python run.py --mode cpu        ^(CPU only^)
echo   python run.py --list-providers  ^(show detected hardware^)
endlocal
