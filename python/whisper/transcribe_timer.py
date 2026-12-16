"""Record for a fixed duration, then transcribe with the openai-whisper package."""
import argparse
from pathlib import Path
import sys

import speech_recognition as sr
import torch
import whisper

sys.path.append(str(Path(__file__).resolve().parent.parent))

from audio_utils import SAMPLE_RATE, pcm16_to_float32  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tiny", help="Model to use",
                        choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--non_english", action="store_true",
                        help="Don't use the English-only model.")
    parser.add_argument("--energy_threshold", default=1000,
                        help="Energy level for mic to detect.", type=int)
    parser.add_argument("--duration", default=10, type=float,
                        help="Recording length in seconds.")
    args = parser.parse_args()

    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    recorder.dynamic_energy_threshold = False

    model = args.model
    if args.model != "large" and not args.non_english:
        model = model + ".en"
    audio_model = whisper.load_model(model)

    print(f"Model loaded. Press Enter to start recording (max {args.duration:g} seconds).")
    input("press to continue...")

    audio = None
    with sr.Microphone(sample_rate=SAMPLE_RATE) as source:
        print(f"Recording... (max {args.duration:g} seconds)")
        try:
            audio = recorder.record(source, duration=args.duration)
        except KeyboardInterrupt:
            print("\nRecording stopped.")
        else:
            print("Recording complete.")

    if audio is None:
        return

    print("Transcribing...")
    audio_data = pcm16_to_float32(audio.get_raw_data())
    result = audio_model.transcribe(audio_data, fp16=torch.cuda.is_available())
    print("\nTranscription:")
    print(result["text"].strip())


if __name__ == "__main__":
    main()
