#!/usr/bin/env python3
"""
FaceFusion Cross-Platform Latency Benchmark
============================================
Auto-detects available hardware accelerators and measures per-model
face swap frame generation latency.

Default behaviour: runs with ALL available hardware acceleration.

Usage:
    python run.py                      # full acceleration (default)
    python run.py --mode cpu           # CPU only
    python run.py --mode full          # all accelerators (explicit)
    python run.py --interactive        # show hardware menu
    python run.py --test NAME          # use inputs/<NAME>/ (default: ol_tychen2female)
    python run.py --no-warmup          # skip warmup run
    python run.py --list-providers     # show detected providers and exit
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_DIR = Path(__file__).resolve().parent
FF_DIR   = REPO_DIR / "facefusion"          # git submodule
INPUTS   = REPO_DIR / "inputs"
OUTPUTS  = REPO_DIR / "outputs"

# ── Models ────────────────────────────────────────────────────────────────────
MODELS = [
    "blendswap_256",
    "ghost_1_256",
    "hififace_unofficial_256",
    "hyperswap_1c_256",
    "inswapper_128",
    "simswap_256",
    "simswap_unofficial_512",
]

DEFAULT_TEST = "ol_tychen2female"

# ── Hardware provider tables ──────────────────────────────────────────────────
PROVIDER_PRIORITY = [
    "tensorrt", "cuda", "rocm", "migraphx",
    "coreml", "openvino", "qnn", "directml", "cpu",
]

ONNX_TO_FF: dict[str, str] = {
    "CUDAExecutionProvider":     "cuda",
    "TensorrtExecutionProvider": "tensorrt",
    "ROCMExecutionProvider":     "rocm",
    "MIGraphXExecutionProvider": "migraphx",
    "CoreMLExecutionProvider":   "coreml",
    "OpenVINOExecutionProvider": "openvino",
    "QNNExecutionProvider":      "qnn",
    "DmlExecutionProvider":      "directml",
    "CPUExecutionProvider":      "cpu",
}

PROVIDER_DESC: dict[str, str] = {
    "tensorrt": "NVIDIA TensorRT",
    "cuda":     "NVIDIA CUDA",
    "rocm":     "AMD ROCm",
    "migraphx": "AMD MIGraphX",
    "coreml":   "Apple CoreML  (Neural Engine / Metal GPU)",
    "openvino": "Intel OpenVINO",
    "qnn":      "Qualcomm QNN  (Snapdragon NPU)",
    "directml": "Microsoft DirectML  (AMD / Intel / NVIDIA on Windows)",
    "cpu":      "CPU  (no hardware acceleration)",
}


# ── Utilities ─────────────────────────────────────────────────────────────────

def build_env() -> dict:
    env = os.environ.copy()
    if platform.system() == "Darwin":
        env["PATH"] = "/opt/homebrew/bin:" + env.get("PATH", "")
    return env


def check_ffmpeg(env: dict) -> None:
    if not shutil.which("ffmpeg", path=env.get("PATH")):
        sys.exit(
            "ERROR: ffmpeg not found.\n"
            "  macOS  : brew install ffmpeg\n"
            "  Linux  : sudo apt install ffmpeg\n"
            "  Windows: https://www.gyan.dev/ffmpeg/builds/  (add to PATH)"
        )


def detect_providers() -> list[str]:
    """Return FaceFusion shortnames of available ONNX providers in priority order."""
    try:
        import onnxruntime as ort
        raw = ort.get_available_providers()
    except ImportError:
        sys.exit("ERROR: onnxruntime not installed. Run setup.sh / setup.bat first.")

    result = []
    for name in PROVIDER_PRIORITY:
        onnx_name = next((k for k, v in ONNX_TO_FF.items() if v == name), None)
        if onnx_name and onnx_name in raw:
            result.append(name)
    return result


def build_modes(available: list[str]) -> dict[str, list[str]]:
    modes: dict[str, list[str]] = {"cpu": ["cpu"]}
    accel = [p for p in available if p != "cpu"]
    if accel:
        modes["full"] = accel + ["cpu"]
    return modes


def video_frame_count(path: Path, env: dict) -> tuple[int, float]:
    """Return (frame_count, fps). Resolves nb_frames vs duration discrepancy."""
    # Primary: nb_frames + r_frame_rate
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,nb_frames",
        "-of", "csv=p=0", str(path),
    ]
    out = subprocess.check_output(cmd, env=env, text=True,
                                  stderr=subprocess.DEVNULL).strip()
    parts = out.split(",")
    fps_str   = parts[0]
    frames_nb = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0

    num, den = fps_str.split("/") if "/" in fps_str else (fps_str, "1")
    r_fps = float(num) / float(den)

    # Fallback: avg_frame_rate + duration
    avg_fps_str = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate",
         "-of", "csv=p=0", str(path)],
        env=env, text=True, stderr=subprocess.DEVNULL).strip()
    an, ad = avg_fps_str.split("/") if "/" in avg_fps_str else (avg_fps_str, "1")
    avg_fps = float(an) / float(ad) if float(ad) else r_fps

    dur_str = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        env=env, text=True, stderr=subprocess.DEVNULL).strip()
    duration = float(dur_str) if dur_str else 0.0

    # If nb_frames disagrees with duration*avg_fps by >10%, recount from duration
    expected = int(duration * avg_fps)
    if frames_nb and abs(frames_nb - expected) / max(expected, 1) < 0.10:
        return frames_nb, avg_fps
    if expected > 0:
        return expected, avg_fps
    return frames_nb or 1, avg_fps


def image_res(path: Path, env: dict) -> str:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)],
        env=env, text=True, stderr=subprocess.DEVNULL).strip()
    w, h = out.split(",")
    return f"{w}×{h}"


# ── Logging ───────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, log_path: Path):
        self._log = open(log_path, "w", encoding="utf-8")

    def __call__(self, msg: str = "", end: str = "\n", flush: bool = False) -> None:
        print(msg, end=end, flush=flush)
        self._log.write(msg + end)
        if flush:
            self._log.flush()

    def flush(self) -> None:
        self._log.flush()

    def close(self) -> None:
        self._log.close()


# ── Benchmark core ────────────────────────────────────────────────────────────

def run_headless(
    source: Path,
    target: Path,
    output: Path,
    model: str,
    providers: list[str],
    jobs_dir: Path,
    env: dict,
) -> tuple[float, str, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "facefusion.py", "headless-run",
        "--source-paths",       str(source),
        "--target-path",        str(target),
        "--output-path",        str(output),
        "--processors",         "face_swapper",
        "--face-swapper-model", model,
        "--execution-providers", *providers,
        "--jobs-path",          str(jobs_dir),
        "--log-level",          "info",
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(FF_DIR),
                         capture_output=True, text=True, env=env)
    return time.perf_counter() - t0, res.stdout + res.stderr, res.returncode


def parse_ff_time(log: str) -> float | None:
    m = re.search(r"processing to video succeeded in ([\d.]+) seconds", log)
    return float(m.group(1)) if m else None


def run_model(
    model: str,
    source: Path,
    target: Path,
    out_dir: Path,
    providers: list[str],
    jobs_base: Path,
    env: dict,
    log: Logger,
    warmup: bool,
) -> dict:
    jobs_dir = jobs_base / model
    jobs_dir.mkdir(parents=True, exist_ok=True)
    final_out = out_dir / "output.mp4"

    if warmup:
        log(f"    warmup ...", end="", flush=True)
        wt, _, rc = run_headless(
            source, target, out_dir / "_warmup.mp4",
            model, providers, jobs_dir, env)
        (out_dir / "_warmup.mp4").unlink(missing_ok=True)
        if rc != 0:
            log(f"  FAILED (rc={rc})")
            return {"model": model, "status": "error"}
        log(f"  {wt:.1f}s", flush=True)

    log(f"    timed  ...", end="", flush=True)
    wt, raw_log, rc = run_headless(
        source, target, final_out,
        model, providers, jobs_dir, env)
    if rc != 0:
        log(f"  FAILED (rc={rc})")
        return {"model": model, "status": "error", "log_tail": raw_log[-600:]}

    ff_t = parse_ff_time(raw_log)
    ref  = ff_t if ff_t else wt
    log((f"  wall={wt:.2f}s  ff={ff_t:.2f}s" if ff_t else f"  wall={wt:.2f}s"),
        flush=True)

    total_frames, video_fps = video_frame_count(target, env)
    return {
        "model":        model,
        "status":       "ok",
        "total_frames": total_frames,
        "video_fps":    round(video_fps, 2),
        "ff_s":         round(ff_t, 3) if ff_t else None,
        "wall_s":       round(wt, 3),
        "ms_per_frame": round(ref / total_frames * 1000, 2) if total_frames else None,
        "rel_fps":      round(total_frames / wt, 2),
    }


# ── Report ────────────────────────────────────────────────────────────────────

def write_report(
    log: Logger,
    test_name: str,
    source: Path,
    target: Path,
    mode_key: str,
    providers: list[str],
    results: list[dict],
    env: dict,
) -> None:
    frames, fps = video_frame_count(target, env)
    src_res = image_res(source, env)

    log()
    log("=" * 66)
    log("  RESULTS SUMMARY")
    log("=" * 66)
    log(f"  Mode   : [{mode_key}]  {' + '.join(PROVIDER_DESC.get(p, p) for p in providers)}")
    log(f"  Test   : {test_name}")
    log(f"  Source : {source.name} ({src_res})")
    log(f"  Target : {target.name} ({frames} frames @ {fps:.0f} fps)")
    log()
    log(f"  {'Model':<32} {'FF(s)':>7} {'ms/frm':>8} {'relFPS':>7} {'Status':>7}")
    log("  " + "-" * 58)
    for r in results:
        if r["status"] == "ok":
            ff   = f"{r['ff_s']:.2f}"         if r.get("ff_s")         else "—"
            ms   = f"{r['ms_per_frame']:.2f}"  if r.get("ms_per_frame") else "—"
            rfps = f"{r['rel_fps']:.2f}"       if r.get("rel_fps")      else "—"
            log(f"  {r['model']:<32} {ff:>7} {ms:>8} {rfps:>7}   ✅")
        else:
            log(f"  {r['model']:<32} {'—':>7} {'—':>8} {'—':>7}   ❌")
    log("  " + "-" * 58)
    log("  FF(s)  : FaceFusion processing time (excl. Python startup + model load)")
    log("  ms/frm : FF(s) × 1000 ÷ total_frames")
    log("  relFPS : total_frames ÷ wall_time")
    log("=" * 66)


# ── Interactive mode menu ─────────────────────────────────────────────────────

def prompt_mode(modes: dict[str, list[str]], available: list[str]) -> str:
    print()
    print("  Detected execution providers:")
    for p in available:
        mark = "✓" if p != "cpu" else "·"
        print(f"    {mark} {PROVIDER_DESC.get(p, p)}")
    print()
    print("  Available modes:")
    options = list(modes.keys())
    for i, key in enumerate(options, 1):
        desc = " + ".join(PROVIDER_DESC.get(p, p) for p in modes[key])
        tag  = "  ← hardware acceleration" if key == "full" else ""
        print(f"    [{i}] {key:<6} {desc}{tag}")
    while True:
        raw = input(f"\n  Select mode [1-{len(options)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FaceFusion cross-platform latency benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", choices=["cpu", "full"], default="full",
                        help="Hardware mode  (default: full — all accelerators)")
    parser.add_argument("--interactive", action="store_true",
                        help="Show provider menu instead of auto-selecting full")
    parser.add_argument("--test", default=DEFAULT_TEST,
                        help=f"Test folder under inputs/  (default: {DEFAULT_TEST})")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Skip warmup run")
    parser.add_argument("--list-providers", action="store_true",
                        help="Print detected providers and exit")
    args = parser.parse_args()

    warmup = not args.no_warmup
    env    = build_env()

    # ── Detect hardware ───────────────────────────────────────────────────────
    available = detect_providers()
    modes     = build_modes(available)

    if args.list_providers:
        print("\nDetected execution providers:")
        for p in available:
            print(f"  {'[accel]' if p != 'cpu' else '[cpu]  '} {PROVIDER_DESC.get(p, p)}")
        print()
        return

    check_ffmpeg(env)

    if not FF_DIR.exists() or not (FF_DIR / "facefusion.py").exists():
        sys.exit(
            f"ERROR: FaceFusion not found at {FF_DIR}\n"
            "Run:  git submodule update --init --recursive"
        )

    test_dir = INPUTS / args.test
    if not test_dir.exists():
        sys.exit(f"ERROR: test folder not found: {test_dir}")

    source = next((test_dir / f for f in ("source.jpg", "source.png", "source.jpeg")
                   if (test_dir / f).exists()), None)
    target = next((test_dir / f for f in ("target.mp4", "target.mov", "target.avi")
                   if (test_dir / f).exists()), None)
    if not source:
        sys.exit(f"ERROR: no source image (source.jpg/png) in {test_dir}")
    if not target:
        sys.exit(f"ERROR: no target video (target.mp4/mov/avi) in {test_dir}")

    # ── Select mode ───────────────────────────────────────────────────────────
    if args.interactive:
        mode_key = prompt_mode(modes, available)
    else:
        mode_key = args.mode
        if mode_key not in modes:
            print(f"  WARNING: no hardware accelerators detected — falling back to cpu")
            mode_key = "cpu"

    providers   = modes[mode_key]
    accel_desc  = " + ".join(PROVIDER_DESC.get(p, p) for p in providers)

    frames, fps = video_frame_count(target, env)
    src_res     = image_res(source, env)
    ts          = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print()
    print("=" * 66)
    print("  FaceFusion — Cross-Platform Face Swap Latency Benchmark")
    print("=" * 66)
    print(f"  Platform : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Date     : {ts}")
    print(f"  Test     : {args.test}")
    print(f"  Models   : {len(MODELS)}")
    print(f"  Source   : {source.name} ({src_res})")
    print(f"  Target   : {target.name} ({frames} frames @ {fps:.0f} fps)")
    print(f"  Warmup   : {'yes (1 run)' if warmup else 'no'}")
    print(f"  Mode     : [{mode_key}] {accel_desc}")
    print()

    # ── Prepare output ────────────────────────────────────────────────────────
    run_ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS / args.test / f"{mode_key}_{run_ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log = Logger(run_dir / "run.log")
    log("=" * 66)
    log("  FaceFusion — Cross-Platform Face Swap Latency Benchmark")
    log("=" * 66)
    log(f"  Date     : {ts}")
    log(f"  Platform : {platform.system()} {platform.release()} ({platform.machine()})")
    log(f"  Python   : {sys.version.split()[0]}")
    log(f"  Mode     : [{mode_key}] {accel_desc}")
    log(f"  Test     : {args.test}")
    log(f"  Models   : {', '.join(MODELS)}")
    log(f"  Source   : {source.name} ({src_res})")
    log(f"  Target   : {target.name} ({frames} frames @ {fps:.0f} fps)")
    log(f"  Warmup   : {'yes' if warmup else 'no'}")
    log()

    jobs_base = Path(tempfile.mkdtemp(prefix="ff_bm_"))
    results   = []

    try:
        for model in MODELS:
            log(f"  [{model}]")
            r = run_model(
                model, source, target,
                run_dir / model,
                providers, jobs_base, env, log, warmup,
            )
            results.append(r)
            if r["status"] == "ok":
                log(f"    → ✅  ff={r.get('ff_s')}s  ms/frame={r.get('ms_per_frame')}")
            else:
                log(f"    → ❌  {r.get('log_tail', '')[-200:]}")
            log()
    finally:
        shutil.rmtree(jobs_base, ignore_errors=True)

    write_report(log, args.test, source, target, mode_key, providers, results, env)

    summary = {
        "date":      ts,
        "platform":  f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python":    sys.version.split()[0],
        "mode":      mode_key,
        "providers": providers,
        "test":      args.test,
        "source":    str(source),
        "target":    str(target),
        "warmup":    warmup,
        "results":   results,
    }
    (run_dir / "results.json").write_text(json.dumps(summary, indent=2))

    log()
    log(f"  Output → {run_dir}")
    log.close()

    ok  = sum(1 for r in results if r["status"] == "ok")
    err = len(results) - ok
    print(f"\n  ✓ Done: {ok} succeeded, {err} failed")
    print(f"  Log  → {run_dir / 'run.log'}")
    print(f"  JSON → {run_dir / 'results.json'}\n")


if __name__ == "__main__":
    main()
