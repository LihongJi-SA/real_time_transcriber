from pathlib import Path
import sys

from transformers import AutoProcessor

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from paths import WHISPER_KV_DIR  # noqa: E402

processor = AutoProcessor.from_pretrained(
    str(WHISPER_KV_DIR) if (WHISPER_KV_DIR / "config.json").is_file() else "NbAiLab/nb-whisper-tiny-beta"
)

output = [27, 13, 78, 1646, 3535, 5, 47, 27, 692, 19, 12204, 66]

print(processor.decode(output))
