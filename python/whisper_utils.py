"""Microphone recording and nb-whisper transcription helpers."""
from datetime import datetime
import threading
import time

import numpy as np
import speech_recognition as sr

from audio_utils import SAMPLE_RATE, pcm16_to_float32

_MODEL_CACHE = {}


def get_device_and_dtype():
    """Pick the fastest available device: CUDA, then Apple MPS, else CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def load_whisper(model_size="small", model_name=None):
    """Load and cache the Hugging Face processor and model."""
    model_name = model_name or f"NbAiLab/nb-whisper-{model_size}-beta"
    if model_name not in _MODEL_CACHE:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        device, dtype = get_device_and_dtype()
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name, torch_dtype=dtype)
        model.to(device).eval()
        _MODEL_CACHE[model_name] = (processor, model, device, dtype)
    return _MODEL_CACHE[model_name]


def transcribe_audio(processor, model, device, dtype, audio_np, language="no", max_new_tokens=448):
    """Transcribe a float32 mono 16 kHz audio array."""
    import torch

    inputs = processor(
        audio_np,
        return_tensors="pt",
        sampling_rate=SAMPLE_RATE,
        language=language,
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)
    with torch.inference_mode():
        generated_ids = model.generate(
            input_features=input_features,
            language=language,
            max_new_tokens=max_new_tokens,
        )
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]


def transcriber(model_size):
    processor, audio_model, device, dtype = load_whisper(model_size)

    input("Press <Enter> to start recording, (better shorter than 30 seconds)")

    audio_np = record_audio()
    if audio_np is None:
        print("No audio is detected...")
        return None

    print("Transcribing...")
    return transcribe_audio(processor, audio_model, device, dtype, audio_np)


def record_audio(energy_threshold=1000):
    """Record from the microphone until Enter is pressed. Returns float32 mono audio or None."""
    recorder = sr.Recognizer()
    recorder.energy_threshold = energy_threshold
    recorder.dynamic_energy_threshold = False

    stop_recording = threading.Event()

    def wait_for_stop():
        try:
            input()
        except EOFError:
            pass
        finally:
            stop_recording.set()

    def show_timer():
        start_time = datetime.now()
        while not stop_recording.is_set():
            elapsed_time = datetime.now() - start_time
            print(f"\rElapsed time: {elapsed_time.seconds} seconds", end="", flush=True)
            time.sleep(1)

    with sr.Microphone(sample_rate=SAMPLE_RATE) as source:
        recorder.adjust_for_ambient_noise(source)
        print("Recording... Press <Enter> to stop.")

        audio_chunks = []
        stop_thread = threading.Thread(target=wait_for_stop, daemon=True)
        timer_thread = threading.Thread(target=show_timer, daemon=True)
        stop_thread.start()
        timer_thread.start()

        try:
            while not stop_recording.is_set():
                try:
                    audio_chunks.append(recorder.listen(source, timeout=1, phrase_time_limit=None))
                except sr.WaitTimeoutError:
                    pass
        finally:
            stop_recording.set()
            timer_thread.join(timeout=1.0)
            stop_thread.join(timeout=1.0)

    print("\nRecording stopped.")
    if not audio_chunks:
        return None

    combined_audio = b"".join(chunk.get_raw_data() for chunk in audio_chunks)
    return pcm16_to_float32(combined_audio)
