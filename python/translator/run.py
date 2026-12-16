from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paths import TRANSLATOR_MODEL  # noqa: E402
from translator.model import ONNXModelExecutor  # noqa: E402


if __name__ == "__main__":
    sentence = "Peter er Ole, fra Bergen, men bor også i Oslo."
    inferer = ONNXModelExecutor(src="no", trg="en")
    inferer.load_onnx_model(TRANSLATOR_MODEL)
    output = inferer.infer(sentence)
    print("raw sentence: ")
    print(sentence)
    print("")
    print("translated sentence: ")
    print(output)
