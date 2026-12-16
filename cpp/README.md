# C++ Transcriber

Standalone C++ implementation (self-contained; includes `models/`, `third_party/`,
`samples/`).

## Build

Dependencies: ONNX Runtime, PortAudio, libsndfile, libsamplerate. CMake searches
`../dependency` / `../../dependency` and Homebrew/system paths automatically.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

## Run

```bash
./build/cpp_demo samples/demo.wav      # transcribe + translate a wav file
./build/cpp_demo --live                # live microphone mode

# Translator benchmark
./build/translator_benchmark --repeats 3 --output ../benchmarks/results/translator_cpp_raw.json
python3 bench/score_benchmark.py ../benchmarks/results/translator_cpp_raw.json \
    --output ../benchmarks/results/translator_cpp.json
```

`models` is a symlink to the shared `../models` weight directory. Model paths are
resolved from the `cpp/` project root: `models/whisper/kv`
(KV-cache Whisper ONNX), `models/whisper/legacy/whisper.onnx` (legacy fallback),
`models/translator/No-En-Transformer.onnx`, `models/translator/voc`, and
`third_party/mosesdecoder/scripts`.
