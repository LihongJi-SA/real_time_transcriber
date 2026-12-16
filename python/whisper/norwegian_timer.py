"""Record until Enter is pressed, then transcribe with nb-whisper."""
import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from whisper_utils import load_whisper, record_audio, transcribe_audio  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--energy_threshold", default=1000, type=int)
    args = parser.parse_args()

    processor, audio_model, device, dtype = load_whisper(args.model)

    print("Model loaded. Press Enter to start recording. Press Enter again to stop recording.")
    input("Press Enter to start recording...")

    audio_np = record_audio(energy_threshold=args.energy_threshold)
    if audio_np is not None:
        print("Transcribing...")
        text = transcribe_audio(processor, audio_model, device, dtype, audio_np)
        print("\nTranscription:")
        print(text)
    else:
        print("No audio is detected...")


if __name__ == "__main__":
    main()
