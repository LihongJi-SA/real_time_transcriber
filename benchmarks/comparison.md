# Python vs C++ benchmark (unified layout)

Measured on Apple M2 (8 CPUs, 8 GB RAM), same model files, sequential warm runs.

## 1. Translator stage (41 sentences × 3 repeats, CPUExecutionProvider)

| Metric | Python (`python/translator/benchmark.py`) | C++ (`./build/translator_benchmark`) |
|---|---:|---:|
| BLEU (13a) / chrF / chrF++ / TER | 64.10 / 78.58 / 77.74 / 24.23 | identical |
| Hypothesis mismatches | **0 / 41** | — |
| Latency mean / median | 145.2 / 138.7 ms | 147.2 / 140.1 ms |
| Latency p95 | 217.3 ms | 220.7 ms |
| Throughput | 6.89 sentences/s | 6.79 sentences/s |
| Tokens/s | 65.2 | 64.1 |
| Pre / inference / post | 0.2 / 144.9 / 0.2 ms | 0.0 / 147.2 / 0.0 ms |
| Init / model load | 7.4 / 116.6 ms | 305.7 / 100.9 ms |
| Peak RSS | 346.7 MB | 571.9 MB |

Raw results: `benchmarks/results/translator_python.json`,
`benchmarks/results/translator_cpp.json`.

## 2. Whisper stage

Python KV-cache vs legacy fused graph (`python/onnx_export/benchmark_whisper.py`):

| Audio | Python KV median | Python legacy median | Speedup | Tokens |
|---|---:|---:|---:|---:|
| `samples/demo1.wav` (4.84 s) | **212.4 ms** | 2,917.4 ms | 13.7× | 19 |
| `samples/demo_long.wav` (8.03 s) | **243.1 ms** | 4,850.3 ms | 20.0× | 31 |
| `samples/demo.wav` (3.14 s) | **198.2 ms** | 1,951.8 ms | 9.8× | 12 |

Python KV breakdown: encoder 144.8–148.7 ms (includes feature extraction), prefill 18.6–18.8 ms, decode 31.2–79.1 ms.

C++ `cpp_demo` (KV cache; whisper timer includes feature extraction):

| Audio | C++ whisper median | C++ translate median |
|---|---:|---:|
| `samples/demo1.wav` | 336.4 ms | 301.2 ms |
| `samples/demo_long.wav` | 345.2 ms | 267.5 ms |
| `samples/demo.wav` | 317.7 ms | 185.7 ms |

C++ KV token IDs match Python KV exactly on `samples/demo1.wav` and `samples/demo.wav`.
On `samples/demo_long.wav` the C++ resampler (libsamplerate) differs slightly from SciPy
`resample_poly`, producing a different token path; C++ mel features match Hugging Face
exactly on identical audio.

## 3. End-to-end (Whisper + translate, medians)

| Audio | Python (KV + translator) | C++ (`cpp_demo`) |
|---|---:|---:|
| `samples/demo1.wav` | 216.8 + 293.8 = **511.1 ms** | 336.4 + 301.2 = 637.7 ms |
| `samples/demo_long.wav` | 252.8 + 480.2 = **734.4 ms** | 345.2 + 267.5 = 612.8 ms* |
| `samples/demo.wav` | 202.7 + 189.0 = **392.4 ms** | 317.7 + 185.7 = 503.4 ms |

`*` C++ translate on `demo_long.wav` is shorter because its transcript differs
(resampling) and its translator processes multi-sentence text as one encoder input,
while Python splits sentences.

Outputs:
- `samples/demo1.wav` — Python: `"Peter, this is Ole. He's from Bergen, but he lives in Oslo."`
  C++: `"Peter, this is Ole, he's from Bergen, but he lives in Oslo."` (Whisper tokens identical; translator sentence-punctuation difference)
- `samples/demo.wav` — Python: `"Ole, this is Peter. He's from Oslo."`
  C++: `"Ole, this is Peter, he's from Oslo."`
- `samples/demo_long.wav` — Python: full 3-sentence translation; C++: `"He's from Oslo, he's from Bergen, but he lives in Oslo."`

Raw whisper results: `benchmarks/results/whisper_python_*.json`,
`benchmarks/results/cpp_e2e.json`.
