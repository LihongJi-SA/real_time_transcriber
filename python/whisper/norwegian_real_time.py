"""Continuous Norwegian transcription from the microphone using nb-whisper."""
import argparse
from pathlib import Path
import sys
from queue import Empty, Queue
from time import sleep

import speech_recognition as sr

sys.path.append(str(Path(__file__).resolve().parent.parent))

from audio_utils import SAMPLE_RATE, pcm16_to_float32  # noqa: E402
from whisper_utils import load_whisper, transcribe_audio  # noqa: E402


def drain_queue(data_queue):
    chunks = []
    while True:
        try:
            chunks.append(data_queue.get_nowait())
        except Empty:
            return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tiny", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--record_timeout", default=3.5, type=float,
                        help="Length of each recorded chunk in seconds.")
    parser.add_argument("--energy_threshold", default=1000, type=int)
    args = parser.parse_args()

    data_queue = Queue()
    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    recorder.dynamic_energy_threshold = False
    source = sr.Microphone(sample_rate=SAMPLE_RATE)

    processor, audio_model, device, dtype = load_whisper(args.model)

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
                text = transcribe_audio(processor, audio_model, device, dtype, audio_np)
                print(text, flush=True)
                transcription.append(text)
            else:
                # Sleep briefly instead of busy-waiting.
                sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop_listening(wait_for_stop=False)

    print("\n\nTranscription:")
    for line in transcription:
        print(line)


if __name__ == "__main__":
    main()
