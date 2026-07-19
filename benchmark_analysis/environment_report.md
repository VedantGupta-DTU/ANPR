# Environment Report

**Date:** 2026-07-18 · **OS:** Windows 11 Home Single Language 10.0.26200 (x64) · **CPU:** AMD Ryzen 7 5700U (8C/16T) · **RAM:** 16 GB · **GPU/CUDA:** none usable (Radeon iGPU; all inference CPU-only)

## Two isolated virtual environments

### 1. `venv/` (repo root) — Python 3.14.6 — analysis-only
Created previously; extended this session. **PyTorch cannot run here** (see Failure log), and neither PaddleOCR nor EasyOCR support Python 3.14 (paddlepaddle publishes **no** cp314 wheels: `pip install paddlepaddle` → "no matching distribution"). Kept for pure-Python analysis (metrics, formatter, DFA, plotting).

Key packages: numpy 2.4.4, pandas 3.0.3, matplotlib 3.11.1, opencv-python-headless 5.0.0.93, rapidfuzz 3.14.5, python-Levenshtein 0.27.3, scipy 1.18.0, scikit-image 0.26.0, transformers 5.14.1, pillow 12.2.0, uv, pefile, msvc-runtime 14.44.

### 2. `C:\Users\acer\anpr312\` — Python 3.12.13 (uv-managed standalone CPython) — **model-execution env**
Created this session with `uv python install 3.12` + `uv venv` (no admin required). This is the environment that actually runs every OCR engine.

| Package | Version | Status |
|---|---|---|
| torch / torchvision | **2.5.1+cpu / 0.20.1+cpu** | imports & runs ✔ |
| paddlepaddle | 3.3.1 | imports & runs ✔ (after vcomp140 fix) |
| paddleocr | 3.x (PP-OCRv5) | ✔ |
| easyocr | 1.7.2 | ✔ |
| transformers / tokenizers | 4.46.3 / 0.20.3 (repo-pinned) | ✔ (TrOCR; DeepSeek-OCR-2 path needs GPU) |
| timm, pytorch-lightning | latest | ✔ (required for `torch.hub baudm/parseq`) |
| opencv-python-headless, pandas, matplotlib, rapidfuzz, python-Levenshtein, scipy, pyyaml, nltk | latest | ✔ |
| msvc-runtime | 14.44.35112 | ✔ (supplies modern VC++ DLLs without admin) |

## Failure log & fixes (reproducibility notes)

1. **`torch >= 2.12` fails on this machine with `OSError [WinError 1114]` loading `c10.dll`** — on *both* Python 3.14 (torch 2.13/2.12 cp314) and Python 3.12 (torch 2.13 cp312). All import-table dependencies (MSVCP140, VCRUNTIME140/_1, dbghelp) load individually; the failure is inside c10's static initializers → build/toolchain incompatibility of recent official CPU wheels with this machine. **Fix: pin `torch==2.5.1+cpu` (older MSVC toolchain) — imports and runs.** Not OneDrive-related (reproduced from local path); not Exploit-Protection/ASLR (all mitigations NOTSET); VC redist was updated to 14.44 app-locally with no effect on new builds.
2. **paddlepaddle has no Python 3.14 wheels** → dedicated Python 3.12 env.
3. **`import paddle` → `DLL load failed importing libpaddle`.** pefile trace: `libpaddle.pyd → phi.dll → mkldnn.dll → VCOMP140.DLL` missing. The system VC redist (14.29, without admin rights to update) does not provide `vcomp140.dll` in a searchable location, and uv's venv python is a trampoline (real process exe = base interpreter under `%APPDATA%\uv\python\...`, so `Scripts\` is *not* the application directory). **Fix: copy `vcomp140.dll` (from the `msvc-runtime` wheel) into the uv base-interpreter directory and into `paddle\libs\`.**
4. `winget` installs (VC redist system-wide, Python 3.12) hang in a non-interactive session (UAC) — avoided entirely via `uv` + app-local DLLs.

## Reproduction (one-liner per step)

```powershell
pip install uv
uv python install 3.12
uv venv --python 3.12 C:\anpr312
uv pip install --python C:\anpr312\Scripts\python.exe "torch==2.5.1" "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python C:\anpr312\Scripts\python.exe easyocr paddleocr paddlepaddle "transformers==4.46.3" "tokenizers==0.20.3" timm pytorch-lightning pandas matplotlib rapidfuzz python-Levenshtein opencv-python-headless pyyaml msvc-runtime
# then copy vcomp140.dll (from msvc-runtime) next to the base python.exe and into paddle\libs
```

## Missing artifacts that limit execution (unchanged from repo state)

- `best.pt` YOLOv8s detector weights — Google Drive only, not present → detection stage cannot run; benchmarking uses the 744 pre-extracted crops in `gcd/eval_crops/`.
- Fine-tuned PARSeq checkpoints (`gcd/checkpoints/*.pt`) — never committed; their per-image predictions are preserved in `gcd/eval_crops/preds_*.csv`.
- DeepSeek-OCR-2 tier requires CUDA GPU — unavailable.
