"""Export nb-whisper to ONNX.

Preferred (split encoder/decoder with KV-cache, exported via Optimum):
    pip install "optimum[exporters,onnxruntime]"
    python python/onnx_export/export.py --model-size tiny

Tested with: optimum==1.24.0, transformers==4.46.3, torch==2.6.0,
onnx==1.23.2, onnxruntime==1.32.0. (transformers 5.x is incompatible with
optimum 1.24, and torch 2.15 changed ONNX external-data handling.)

Legacy single-graph export (encoder + decoder in one graph; slow because the
whole graph is re-run for every generated token):
    python python/onnx_export/export.py --legacy --model-size tiny
"""
import argparse
import sys
from pathlib import Path

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from paths import WHISPER_KV_DIR, WHISPER_LEGACY_MODEL  # noqa: E402

MODEL_SIZES = ["tiny", "base", "small", "medium", "large"]


def whisper_start_tokens(processor):
    """Decoder prompt tokens: <|startoftranscript|>, <|language|>, <|transcribe|>, <|notimestamps|>."""
    tokenizer = processor.tokenizer
    tokens = ["<|startoftranscript|>", "<|no|>", "<|transcribe|>", "<|notimestamps|>"]
    ids = []
    for token in tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            ids.append(token_id)
    return ids or [50258]


def export_with_optimum(model_id, output_dir):
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = ORTModelForSpeechSeq2Seq.from_pretrained(model_id, export=True)
    model.save_pretrained(output_dir)
    AutoProcessor.from_pretrained(model_id).save_pretrained(output_dir)
    print(f"Exported split ONNX model to {output_dir}")


def export_legacy(model_id, output_path, opset=17):
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id).eval()

    dummy_audio = np.random.randn(16000 * 5).astype(np.float32)
    input_features = processor(dummy_audio, sampling_rate=16000, return_tensors="pt").input_features
    decoder_input_ids = torch.tensor([whisper_start_tokens(processor)], dtype=torch.long)
    print(input_features.size(), decoder_input_ids.size())

    class WhisperLogits(torch.nn.Module):
        def __init__(self, whisper_model):
            super().__init__()
            self.whisper_model = whisper_model

        def forward(self, encoder_input, decoder_input):
            return self.whisper_model(
                input_features=encoder_input,
                decoder_input_ids=decoder_input,
            ).logits

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        logits = WhisperLogits(model)(input_features, decoder_input_ids)
        print(logits.size())
        torch.onnx.export(
            WhisperLogits(model),
            (input_features, decoder_input_ids),
            str(output_path),
            input_names=["encoder_input", "decoder_input"],
            output_names=["output"],
            dynamic_axes={
                "encoder_input": {0: "batch_size"},
                "decoder_input": {0: "batch_size", 1: "decoder_sequence"},
                "output": {0: "batch_size", 1: "decoder_sequence"},
            },
            do_constant_folding=True,
            opset_version=opset,
        )
    print(f"Exported legacy ONNX model to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", default="tiny", choices=MODEL_SIZES)
    parser.add_argument("--model-id", default=None, help="Full HF model id (overrides --model-size)")
    parser.add_argument("--legacy", action="store_true", help="Export the old single-graph model")
    parser.add_argument("--output", default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model_id = args.model_id or f"NbAiLab/nb-whisper-{args.model_size}-beta"
    if args.legacy:
        export_legacy(model_id, args.output or WHISPER_LEGACY_MODEL, opset=args.opset)
    else:
        export_with_optimum(model_id, args.output or WHISPER_KV_DIR)


if __name__ == "__main__":
    main()
