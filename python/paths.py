"""Central filesystem paths for the standalone Python implementation."""
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parent

# Standalone layout: models/, third_party/ and samples/ live inside python/.
# Fallback keeps compatibility if assets are still placed in the parent folder.
PROJECT_ROOT = PYTHON_DIR if (PYTHON_DIR / "models").is_dir() else PYTHON_DIR.parent

MODELS_DIR = PROJECT_ROOT / "models"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
SAMPLES_DIR = PROJECT_ROOT / "samples"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"

WHISPER_KV_DIR = MODELS_DIR / "whisper" / "kv"
WHISPER_LEGACY_MODEL = MODELS_DIR / "whisper" / "legacy" / "whisper.onnx"
TRANSLATOR_MODEL = MODELS_DIR / "translator" / "No-En-Transformer.onnx"
TRANSLATOR_VOC_DIR = MODELS_DIR / "translator" / "voc"

MOSES_DIR = THIRD_PARTY_DIR / "mosesdecoder"
SUBWORD_NMT_DIR = THIRD_PARTY_DIR / "subword-nmt"

SAMPLE_DEMO = SAMPLES_DIR / "demo.wav"            # short 3.14 s demo
SAMPLE_DEMO_1 = SAMPLES_DIR / "demo1.wav"         # 4.84 s demo
SAMPLE_DEMO_LONG = SAMPLES_DIR / "demo_long.wav"  # 8.03 s demo
