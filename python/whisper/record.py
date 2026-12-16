"""Print the shape of audio chunks captured from the microphone."""
from pathlib import Path
import sys
from queue import Empty, Queue
from time import sleep

import speech_recognition as sr

sys.path.append(str(Path(__file__).resolve().parent.parent))

from audio_utils import SAMPLE_RATE, pcm16_to_float32  # noqa: E402

source = sr.Microphone(sample_rate=SAMPLE_RATE)
recorder = sr.Recognizer()
recorder.energy_threshold = 1000
recorder.dynamic_energy_threshold = False

record_timeout = 2

data_queue = Queue()

with source:
    recorder.adjust_for_ambient_noise(source)


def record_callback(_, audio: sr.AudioData) -> None:
    data_queue.put(audio.get_raw_data())


stop_listening = recorder.listen_in_background(source, record_callback, phrase_time_limit=record_timeout)

try:
    while True:
        chunks = []
        while True:
            try:
                chunks.append(data_queue.get_nowait())
            except Empty:
                break
        if chunks:
            audio_np = pcm16_to_float32(b"".join(chunks))
            print(audio_np.shape)
        else:
            sleep(0.25)
except KeyboardInterrupt:
    pass
finally:
    stop_listening(wait_for_stop=False)
