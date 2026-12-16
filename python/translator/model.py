import re
import sys
from itertools import islice
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as rt

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from paths import MOSES_DIR, SUBWORD_NMT_DIR  # noqa: E402
from paths import TRANSLATOR_VOC_DIR as VOCAB_DIR  # noqa: E402
from translator.moses import PersistentPipeline  # noqa: E402
from translator.utils import beam_search, get_session_io, glue_tokens_sentence  # noqa: E402

# Bundle subword-nmt so BPE runs in-process instead of spawning a Python subprocess per sentence.
if str(SUBWORD_NMT_DIR) not in sys.path:
    sys.path.insert(0, str(SUBWORD_NMT_DIR))

MAX_INPUT_LEN = 128
SOS_ID = 1
EOS_ID = 2
PAD_ID = 0


class ONNXModelExecutor:
    def __init__(self, src: str, trg: str, voc_size=16000):
        self.src, self.trg = src, trg
        self.src_dict = self.load_voc_dict(src, voc_size)
        self.trg_dict = self.load_voc_dict(trg, voc_size)
        self.unk_id = self.src_dict.get("<unk>", 3)
        self.reverse_trg_dict = {v: k for k, v in self.trg_dict.items()}
        self.session = None
        self.line_symbols: List[str] = []
        self._bpe = None
        self._pre_pipeline = None
        self._post_pipeline = None

    @staticmethod
    def load_voc_dict(lang, voc_size):
        voc_table = {}
        with open(VOCAB_DIR / f"voc_{lang}.txt", "r", encoding="utf-8") as voc_source:
            for line in islice(voc_source, voc_size):
                line = line.strip()
                if not line:
                    continue
                token, index_str = line.split()
                voc_table[token] = int(index_str)
        return voc_table

    def load_onnx_model(self, model_path, providers=None):
        path = Path(model_path)
        if not path.exists():
            raise RuntimeError(f"File is not found: {model_path}")
        available = rt.get_available_providers()
        if providers is None:
            # CUDA when available; CoreML is intentionally not auto-selected:
            # on Apple Silicon it measured ~2x slower than CPU for this model.
            preferred = [
                provider
                for provider in ("CUDAExecutionProvider",)
                if provider in available
            ] + ["CPUExecutionProvider"]
        else:
            preferred = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        self.session = rt.InferenceSession(str(path), providers=preferred)
        get_session_io(self.session)

    def _get_bpe(self):
        if self._bpe is None:
            from subword_nmt.apply_bpe import BPE

            with open(VOCAB_DIR / f"bpecode.{self.src}", "r", encoding="utf-8") as codes:
                self._bpe = BPE(codes)
        return self._bpe

    def _get_pre_pipeline(self):
        if self._pre_pipeline is None:
            self._pre_pipeline = PersistentPipeline([
                [MOSES_DIR / "scripts/tokenizer/normalize-punctuation.perl", "-l", self.src],
                [MOSES_DIR / "scripts/tokenizer/tokenizer.perl", "-l", self.src],
                [
                    MOSES_DIR / "scripts/recaser/truecase.perl",
                    "--model",
                    VOCAB_DIR / f"truecase-model.{self.src}",
                ],
            ])
        return self._pre_pipeline

    def _get_post_pipeline(self):
        if self._post_pipeline is None:
            self._post_pipeline = PersistentPipeline([
                [MOSES_DIR / "scripts/recaser/detruecase.perl"],
                [MOSES_DIR / "scripts/tokenizer/detokenizer.perl", "-l", self.trg],
            ])
        return self._post_pipeline

    def close(self):
        if self._pre_pipeline is not None:
            self._pre_pipeline.close()
            self._pre_pipeline = None
        if self._post_pipeline is not None:
            self._post_pipeline.close()
            self._post_pipeline = None

    def preprocessing(self, lines_to_translate: str) -> str:
        lines_to_translate = self._get_pre_pipeline().run(lines_to_translate)

        bpe = self._get_bpe()
        return "".join(bpe.process_line(line) for line in lines_to_translate.splitlines(keepends=True))

    def convert_to_token_id(self, tokens: List[str]) -> List[int]:
        token_ids = [self.src_dict.get(token, self.unk_id) for token in tokens]
        token_ids = [SOS_ID] + token_ids[: MAX_INPUT_LEN - 2] + [EOS_ID]
        return token_ids

    def generate_encoder_decoder_input(self, lines_to_translate: str):
        self.line_symbols = []
        lines_to_translate = self.preprocessing(lines_to_translate)
        sentences = re.findall(r"[^.!?]+[.!?]?", lines_to_translate)
        sentences = [s.strip() for s in sentences if s.strip()]

        for sentence in sentences:
            self.line_symbols.append(sentence[-1])

        tokens_ids = [self.convert_to_token_id(sentence.split()) for sentence in sentences]

        encoder_inputs, decoder_inputs = [], []
        for token_ids in tokens_ids:
            encoder_input = np.full((1, MAX_INPUT_LEN), PAD_ID, dtype=np.int64)
            encoder_input[0, : len(token_ids)] = token_ids
            decoder_input = np.array([[SOS_ID]], dtype=np.int64)
            encoder_inputs.append(encoder_input)
            decoder_inputs.append(decoder_input)

        return encoder_inputs, decoder_inputs

    def postprocessing(self, lines: str) -> str:
        return self._get_post_pipeline().run(lines)

    def infer(self, lines_to_translate: str):
        encoder_inputs, decoder_inputs = self.generate_encoder_decoder_input(lines_to_translate)
        if not encoder_inputs:
            return ""

        outputs_buffer = ""
        for index, (encoder_input, decoder_input) in enumerate(zip(encoder_inputs, decoder_inputs)):
            output = beam_search(self.session, encoder_input, decoder_input, beam_width=1)
            tokens = [self.reverse_trg_dict.get(int(token), "<unk>") for token in output][1:-1]
            output = glue_tokens_sentence(tokens)

            if not re.search(r"[.!?]$", output) and re.search(r"\w+$", output):
                output += " " + self.line_symbols[index]
            outputs_buffer += output + " "

        return self.postprocessing(outputs_buffer)
