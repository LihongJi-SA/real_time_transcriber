"""Real-time transcription with the openai-whisper package."""
import argparse
from pathlib import Path
import sys
from queue import Empty, Queue
from time import sleep

import speech_recognition as sr
import torch
import whisper

sys.path.append(str(Path(__file__).resolve().parent.parent))

from audio_utils import SAMPLE_RATE, pcm16_to_float32  # noqa: E402


def drain_queue(data_queue):
    chunks = []
    while True:
        try:
            chunks.append(data_queue.get_nowait())
        except Empty:
            return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tiny", help="Model to use",
                        choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--non_english", action="store_true",
                        help="Don't use the English-only model.")
    parser.add_argument("--energy_threshold", default=1000,
                        help="Energy level for mic to detect.", type=int)
    parser.add_argument("--record_timeout", default=3,
                        help="How real time the recording is in seconds.", type=float)
    args = parser.parse_args()

    data_queue = Queue()
    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    recorder.dynamic_energy_threshold = False
    source = sr.Microphone(sample_rate=SAMPLE_RATE)

    model = args.model
    if args.model != "large" and not args.non_english:
        model = model + ".en"
    audio_model = whisper.load_model(model)

    with source:
        recorder.adjust_for_ambient_noise(source)

    def record_callback(_, audio: sr.AudioData) -> None:
        data_queue.put(audio.get_raw_data())

    stop_listening = recorder.listen_in_background(
        source, record_callback, phrase_time_limit=args.record_timeout
    )

    transcription = []
    print("Model loaded.\n")

    try:
        while True:
            audio_data = drain_queue(data_queue)
            if audio_data:
                audio_np = pcm16_to_float32(audio_data)
                result = audio_model.transcribe(audio_np, fp16=torch.cuda.is_available())
                text = result["text"].strip()
                print(text, flush=True)
                transcription.append(text)
            else:
                sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stop_listening(wait_for_stop=False)

    print("\n\nTranscription:")
    for line in transcription:
        print(line)


if __name__ == "__main__":
    main()
