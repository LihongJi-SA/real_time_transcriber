"""Benchmark KV-cache split Whisper ONNX against the legacy fused ONNX graph.

Checks that both produce identical tokens/text and reports latency, token speed,
and KV-cache phase breakdown. Usage:
    python python/onnx_export/benchmark_whisper.py --repeats 5
"""
import argparse
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from audio_utils import SAMPLE_RATE, load_audio_file  # noqa: E402
from paths import SAMPLE_DEMO_1, WHISPER_KV_DIR, WHISPER_LEGACY_MODEL  # noqa: E402
from onnx_export.kv_runner import (  # noqa: E402
    WhisperKVModel,
    whisper_eos_token,
    whisper_prompt_tokens,
)


def run_legacy_benchmark(model_path, processor, audio_np, repeats, max_new_tokens=448, language="no"):
    import onnxruntime as ort

    t0 = time.perf_counter()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0

    encoder_input_name = session.get_inputs()[0].name
    decoder_input_name = session.get_inputs()[1].name
    output_name = session.get_outputs()[0].name
    features = processor(audio_np, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features.astype(np.float32)
    prompt = whisper_prompt_tokens(processor, language=language)
    end_token = whisper_eos_token(processor)

    def run_once():
        t0 = time.perf_counter()
        decoder_input = np.array([prompt], dtype=np.int64)
        generated = []
        calls = 0
        for _ in range(max_new_tokens):
            logits = session.run(
                [output_name],
                {encoder_input_name: features, decoder_input_name: decoder_input},
            )[0]
            calls += 1
            next_token = int(np.argmax(logits[0, -1, :]))
            if next_token == end_token:
                break
            generated.append(next_token)
            decoder_input = np.concatenate(
                [decoder_input, np.array([[next_token]], dtype=np.int64)], axis=1
            )
        elapsed = time.perf_counter() - t0
        return generated, calls, elapsed

    run_once()  # warm-up
    runs = [run_once() for _ in range(repeats)]
    times = [r[2] for r in runs]
    tokens = [len(r[0]) for r in runs]
    return {
        "load_s": load_s,
        "median_ms": statistics.median(times) * 1000,
        "mean_ms": statistics.mean(times) * 1000,
        "min_ms": min(times) * 1000,
        "max_ms": max(times) * 1000,
        "calls_per_sentence": statistics.mean(r[1] for r in runs),
        "generated_tokens": tokens[0],
        "tokens_per_second": tokens[0] / statistics.median(times),
        "token_ids": runs[-1][0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", default=str(SAMPLE_DEMO_1))
    parser.add_argument("--model-dir", default=str(WHISPER_KV_DIR))
    parser.add_argument("--legacy-model", default=str(WHISPER_LEGACY_MODEL))
    parser.add_argument("--processor", default=None, help="Processor for legacy run (defaults to --model-dir)")
    parser.add_argument("--language", default="no")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-legacy", action="store_true")
    parser.add_argument("--output", default=None, help="Write JSON results to this path")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    audio_np = load_audio_file(args.audio, target_sr=SAMPLE_RATE)

    t0 = time.perf_counter()
    kv_model = WhisperKVModel(args.model_dir)
    kv_load_s = time.perf_counter() - t0
    kv_model.transcribe(audio_np, language=args.language)  # warm-up
    kv_runs = []
    for _ in range(args.repeats):
        text = kv_model.transcribe(audio_np, language=args.language)
        kv_runs.append({
            "text": text,
            "token_ids": list(kv_model.last_token_ids),
            **kv_model.last_timings,
        })

    kv_times = [r["total_s"] for r in kv_runs]
    kv_tokens = kv_runs[0]["generated_tokens"]
    results = {
        "audio": str(args.audio),
        "providers": kv_model.providers,
        "kv_cache": {
            "load_s": kv_load_s,
            "median_ms": statistics.median(kv_times) * 1000,
            "mean_ms": statistics.mean(kv_times) * 1000,
            "min_ms": min(kv_times) * 1000,
            "max_ms": max(kv_times) * 1000,
            "encoder_ms": statistics.median(r["encoder_s"] for r in kv_runs) * 1000,
            "prefill_ms": statistics.median(r["prefill_s"] for r in kv_runs) * 1000,
            "decode_ms": statistics.median(r["decode_s"] for r in kv_runs) * 1000,
            "decoder_steps": kv_runs[0]["steps"],
            "generated_tokens": kv_tokens,
            "tokens_per_second": kv_tokens / statistics.median(kv_times),
            "token_ids": kv_runs[0]["token_ids"],
            "text": kv_runs[0]["text"],
        },
    }

    if not args.skip_legacy and Path(args.legacy_model).is_file():
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.processor or args.model_dir)
        legacy = run_legacy_benchmark(
            args.legacy_model, processor, audio_np, args.repeats, language=args.language
        )
        legacy_prompt_len = len(whisper_prompt_tokens(processor, language=args.language))
        kv_generated_ids = results["kv_cache"]["token_ids"][legacy_prompt_len:]
        legacy["text_parity"] = results["kv_cache"]["text"] == processor.tokenizer.decode(
            legacy["token_ids"], skip_special_tokens=True
        )
        legacy["token_parity"] = kv_generated_ids == legacy["token_ids"]
        legacy["speedup"] = legacy["median_ms"] / results["kv_cache"]["median_ms"]
        results["legacy"] = legacy

    print("=" * 72)
    print("WHISPER ONNX BENCHMARK: KV-cache split vs legacy fused graph")
    print("=" * 72)
    kv = results["kv_cache"]
    print(f"Audio          : {results['audio']}")
    print(f"Providers      : {', '.join(results['providers'])}")
    print(f"Generated      : {kv['generated_tokens']} tokens | {kv['decoder_steps']} cached decode steps")
    print(f"Text           : {kv['text'].strip()}")
    print()
    print(f"KV-cache model : load {kv['load_s']:.2f}s | median {kv['median_ms']:.1f} ms "
          f"(min {kv['min_ms']:.1f}, max {kv['max_ms']:.1f}) | {kv['tokens_per_second']:.1f} tokens/s")
    print(f"  breakdown    : encoder {kv['encoder_ms']:.1f} ms | prefill {kv['prefill_ms']:.1f} ms | "
          f"decode {kv['decode_ms']:.1f} ms")
    if "legacy" in results:
        lg = results["legacy"]
        print()
        print(f"Legacy fused   : load {lg['load_s']:.2f}s | median {lg['median_ms']:.1f} ms "
              f"| {lg['tokens_per_second']:.1f} tokens/s | {lg['calls_per_sentence']:.0f} calls")
        print(f"Speedup        : {lg['speedup']:.1f}x faster (median)")
        print(f"Text parity    : {lg['text_parity']} | Token parity: {lg['token_parity']}")
    print()

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(f"Saved JSON report to {args.output}")


if __name__ == "__main__":
    main()
