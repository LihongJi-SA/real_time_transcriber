"""Shared audio helpers: PCM conversion, resampling and file loading."""
from math import gcd

import numpy as np

SAMPLE_RATE = 16000


def pcm16_to_float32(raw: bytes) -> np.ndarray:
    """Convert little-endian 16-bit PCM bytes to float32 in [-1, 1]."""
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Resample mono float audio. Uses polyphase resampling (fast) when scipy is available."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        factor = gcd(int(orig_sr), int(target_sr))
        return resample_poly(audio, target_sr // factor, orig_sr // factor).astype(np.float32)
    except ImportError:
        import librosa

        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def load_audio_file(path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as mono float32 at target_sr."""
    try:
        import soundfile as sf

        audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except ImportError:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(str(path)) as source:
            data = recognizer.record(source)
        sample_rate = data.sample_rate
        audio = pcm16_to_float32(data.get_raw_data())

    return resample_audio(audio, sample_rate, target_sr)
