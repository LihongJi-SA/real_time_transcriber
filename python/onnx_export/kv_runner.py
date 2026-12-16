"""Self-contained ONNX Runtime runner for Whisper with encoder/decoder split and KV-cache.

Expects the split layout produced by `onnx_export/export.py` (default Optimum path):
    encoder_model.onnx            mel features -> encoder_hidden_states
    decoder_model.onnx            prompt prefill -> logits + present KV cache
    decoder_with_past_model.onnx  one token + past KV cache -> logits + updated cache

The encoder runs once per utterance; every subsequent decoding step feeds only the
new token and the cached self/cross-attention K/V tensors.
"""
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
REQUIRED_FILES = ("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx")


def _valid_token_id(tokenizer, token_id):
    return token_id is not None and token_id != tokenizer.unk_token_id


def whisper_prompt_tokens(processor, language="no", task="transcribe"):
    """Build decoder prompt tokens: <|startoftranscript|>, <|lang|>, <|task|>, <|notimestamps|>."""
    tokenizer = processor.tokenizer
    tokens = ["<|startoftranscript|>"]
    if language:
        tokens.append(f"<|{language}|>")
    if task:
        tokens.append(f"<|{task}|>")
    tokens.append("<|notimestamps|>")

    ids = []
    for token in tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if not _valid_token_id(tokenizer, token_id):
            if token == "<|startoftranscript|>":
                token_id = tokenizer.bos_token_id
            if not _valid_token_id(tokenizer, token_id):
                continue
        ids.append(int(token_id))
    if not ids:
        raise ValueError("Could not build Whisper prompt tokens from the tokenizer")
    return ids


def whisper_eos_token(processor):
    tokenizer = processor.tokenizer
    token_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if not _valid_token_id(tokenizer, token_id):
        token_id = tokenizer.eos_token_id
    return int(token_id)


class WhisperKVModel:
    def __init__(self, model_dir, provider="CPUExecutionProvider"):
        import onnxruntime as ort
        from transformers import AutoProcessor

        self.model_dir = Path(model_dir)
        missing = [name for name in REQUIRED_FILES if not (self.model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing KV-cache ONNX files in {self.model_dir}: {', '.join(missing)}"
            )

        self.processor = AutoProcessor.from_pretrained(str(self.model_dir))

        available = ort.get_available_providers()
        providers = []
        for candidate in (provider, "CPUExecutionProvider"):
            if candidate and candidate in available and candidate not in providers:
                providers.append(candidate)
        providers = providers or ["CPUExecutionProvider"]

        def session(filename):
            return ort.InferenceSession(str(self.model_dir / filename), providers=providers)

        self.encoder = session("encoder_model.onnx")
        self.decoder = session("decoder_model.onnx")
        self.decoder_with_past = session("decoder_with_past_model.onnx")
        self.providers = self.encoder.get_providers()

        self.decoder_input_names = [i.name for i in self.decoder.get_inputs()]
        self.decoder_output_names = [o.name for o in self.decoder.get_outputs()]
        self.past_input_names = [i.name for i in self.decoder_with_past.get_inputs()]
        self.past_output_names = [o.name for o in self.decoder_with_past.get_outputs()]

        self._required_past_inputs = [
            name for name in self.past_input_names
            if name not in ("input_ids", "encoder_hidden_states", "cache_position")
        ]
        self.last_timings = {}
        self.last_token_ids = []

    @staticmethod
    def _present_to_past(name):
        if name.startswith("present."):
            return "past_key_values." + name[len("present."):]
        return name

    def transcribe(self, audio_np, language="no", task="transcribe", max_new_tokens=448):
        import time

        t0 = time.perf_counter()
        inputs = self.processor(
            audio_np,
            sampling_rate=SAMPLE_RATE,
            return_tensors="np",
        )
        input_features = inputs.input_features.astype(np.float32)
        encoder_hidden = self.encoder.run(None, {"input_features": input_features})[0]
        t_encoder = time.perf_counter()

        prompt = whisper_prompt_tokens(self.processor, language=language, task=task)
        eos_token = whisper_eos_token(self.processor)

        prefill_feeds = {
            "input_ids": np.array([prompt], dtype=np.int64),
            "encoder_hidden_states": encoder_hidden,
        }
        if "cache_position" in self.decoder_input_names:
            prefill_feeds["cache_position"] = np.arange(len(prompt), dtype=np.int64)

        prefill_out = dict(zip(
            self.decoder_output_names,
            self.decoder.run(None, prefill_feeds),
        ))
        past = {}
        for name, value in prefill_out.items():
            past_name = self._present_to_past(name)
            if past_name in self._required_past_inputs:
                past[past_name] = value
        missing = [name for name in self._required_past_inputs if name not in past]
        if missing:
            raise RuntimeError(f"Prefill did not produce required cache inputs: {missing}")

        next_token = int(np.argmax(prefill_out["logits"][0, -1]))
        generated = []
        if next_token != eos_token and max_new_tokens > 0:
            generated.append(next_token)
        t_prefill = time.perf_counter()

        position = len(prompt)
        steps = 0
        while generated and len(generated) < max_new_tokens:
            feeds = {
                "input_ids": np.array([[generated[-1]]], dtype=np.int64),
                **past,
            }
            if "cache_position" in self.past_input_names:
                feeds["cache_position"] = np.array([position], dtype=np.int64)
            if "encoder_hidden_states" in self.past_input_names:
                feeds["encoder_hidden_states"] = encoder_hidden

            step_out = dict(zip(
                self.past_output_names,
                self.decoder_with_past.run(None, feeds),
            ))
            steps += 1
            next_token = int(np.argmax(step_out["logits"][0, -1]))
            if next_token == eos_token:
                break
            generated.append(next_token)
            for name in self.past_output_names:
                if name.startswith("present."):
                    past_name = self._present_to_past(name)
                    if past_name in past:
                        past[past_name] = step_out[name]
            position += 1
        t_end = time.perf_counter()

        self.last_token_ids = prompt + generated
        self.last_timings = {
            "encoder_s": t_encoder - t0,
            "prefill_s": t_prefill - t_encoder,
            "decode_s": t_end - t_prefill,
            "total_s": t_end - t0,
            "steps": steps,
            "prompt_tokens": len(prompt),
            "generated_tokens": len(generated),
        }
        return self.processor.batch_decode([self.last_token_ids], skip_special_tokens=True)[0]
