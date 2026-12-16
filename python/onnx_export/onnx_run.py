"""Run the exported Whisper ONNX model on an audio file.

Supports two layouts:
  * Split encoder/decoder with KV-cache exported by `onnx_export/export.py`
    (default; uses onnx_export/kv_runner.py, only needs onnxruntime + transformers):
      python python/onnx_export/onnx_run.py --model-dir models/whisper/kv --audio samples/demo1.wav
  * Legacy single-graph model (encoder+decoder together, slow):
      python python/onnx_export/onnx_run.py --model models/whisper/legacy/whisper.onnx --audio samples/demo1.wav
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from audio_utils import SAMPLE_RATE, load_audio_file  # noqa: E402
from paths import SAMPLE_DEMO_1, WHISPER_KV_DIR, WHISPER_LEGACY_MODEL  # noqa: E402

try:
    from onnx_export.kv_runner import (  # noqa: E402
        WhisperKVModel,
        whisper_eos_token,
        whisper_prompt_tokens,
    )
except ImportError:
    from kv_runner import (  # noqa: E402
        WhisperKVModel,
        whisper_eos_token,
        whisper_prompt_tokens,
    )


def run_optimum(model_dir, audio_np, language="no", task="transcribe"):
    """Fallback for Optimum-exported directories with a merged decoder."""
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = ORTModelForSpeechSeq2Seq.from_pretrained(str(model_dir))
    inputs = processor(audio_np, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    generated_ids = model.generate(
        input_features=inputs.input_features,
        language=language,
        task=task,
    )
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]


def run_legacy(model_path, processor, audio_np, max_new_tokens=448, language="no",
               session=None, task="transcribe"):
    """Run the fused single-graph model (reruns encoder + decoder for every token)."""
    import onnxruntime as ort

    if session is None:
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    encoder_input_name = session.get_inputs()[0].name
    decoder_input_name = session.get_inputs()[1].name
    output_name = session.get_outputs()[0].name

    encoder_input = processor(
        audio_np, return_tensors="np", sampling_rate=SAMPLE_RATE
    ).input_features.astype(np.float32)

    tokenizer = processor.tokenizer
    end_token = whisper_eos_token(processor)
    prompt = whisper_prompt_tokens(processor, language=language, task=task)
    decoder_input = np.array([prompt], dtype=np.int64)
    generated = []

    for _ in range(max_new_tokens):
        output = session.run(
            [output_name],
            {encoder_input_name: encoder_input, decoder_input_name: decoder_input},
        )[0]
        next_token = int(np.argmax(output[0, -1, :]))
        if next_token == end_token:
            break
        generated.append(next_token)
        decoder_input = np.concatenate(
            [decoder_input, np.array([[next_token]], dtype=np.int64)], axis=1
        )

    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", default=str(SAMPLE_DEMO_1))
    parser.add_argument("--model-size", default="tiny", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--model-dir", default=str(WHISPER_KV_DIR),
                        help="Directory of the split encoder/decoder KV-cache ONNX export")
    parser.add_argument("--model", default=str(WHISPER_LEGACY_MODEL),
                        help="Path to a legacy single-graph ONNX model")
    parser.add_argument("--processor", default=None,
                        help="Local processor directory (defaults to HF model id)")
    parser.add_argument("--language", default="no")
    parser.add_argument("--max-new-tokens", type=int, default=448)
    parser.add_argument("--provider", default="CPUExecutionProvider",
                        help="ONNX Runtime provider for the KV-cache runner (CPU is fastest for Whisper)")
    args = parser.parse_args()

    audio_np = load_audio_file(args.audio, target_sr=SAMPLE_RATE)

    model_dir = Path(args.model_dir)
    if (model_dir / "encoder_model.onnx").is_file() and (model_dir / "decoder_with_past_model.onnx").is_file():
        model = WhisperKVModel(model_dir, provider=args.provider)
        text = model.transcribe(
            audio_np,
            language=args.language,
            max_new_tokens=args.max_new_tokens,
        )
    elif model_dir.is_dir() and (model_dir / "config.json").exists():
        text = run_optimum(model_dir, audio_np, language=args.language)
    else:
        from transformers import AutoProcessor

        model_id = args.processor or f"NbAiLab/nb-whisper-{args.model_size}-beta"
        processor = AutoProcessor.from_pretrained(model_id)
        text = run_legacy(args.model, processor, audio_np, max_new_tokens=args.max_new_tokens,
                          language=args.language)

    print(text)


if __name__ == "__main__":
    main()
