# Python Transcriber

Standalone Python implementation (self-contained; includes `models/`, `third_party/`,
`samples/`).

## Setup

```bash
# GUI-only runtime (onnxruntime, transformers, audio, microphone) — lighter, no torch:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gui.txt

# Full toolchain (also HF torch whisper scripts, export, benchmarks):
# pip install -r requirements.txt
```

The GUI launcher automatically uses `python/.venv` when present and will create it
from `requirements-gui.txt` on first run if no suitable Python environment is found.

## Run

```bash
# Desktop window (audio file or microphone; NO→EN / EN→NO language switch button)
./run_gui.command            # macOS double-click / shell
# or
python gui.py
python gui.py samples/demo1.wav

# Terminal microphone mode (press Enter to start/stop, then translates)
python main.py --model tiny

# Whisper ONNX KV-cache transcription on a file
python onnx_export/onnx_run.py --audio samples/demo1.wav

# Translation demo
python translator/run.py

# Benchmarks
python translator/benchmark.py --repeats 3 --output ../benchmarks/results/translator_python.json
python onnx_export/benchmark_whisper.py --audio samples/demo1.wav --repeats 5
```

`models` is a symlink to the shared `../models` weight directory; `third_party/` and
`samples/` live next to this file. Paths resolve from `paths.py`. The translator uses persistent `perl` workers for Moses scripts; `perl` must be
available on PATH.
