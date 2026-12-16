"""Compare/verify Hugging Face nb-whisper transcription on a demo audio file."""
import argparse
import sys
from pathlib import Path

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from audio_utils import SAMPLE_RATE, load_audio_file  # noqa: E402
from paths import SAMPLE_DEMO_LONG  # noqa: E402
from whisper_utils import load_whisper, transcribe_audio  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", default="tiny", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--audio", default=str(SAMPLE_DEMO_LONG))
    args = parser.parse_args()

    processor, model, device, dtype = load_whisper(args.model_size)
    audio_np = load_audio_file(args.audio, target_sr=SAMPLE_RATE)
    print(audio_np.shape, device, dtype)

    text = transcribe_audio(processor, model, device, dtype, audio_np)
    print(text)


if __name__ == "__main__":
    main()
