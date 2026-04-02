"""
audio_utils.py
Shared audio loading utility.
Tries multiple backends in order until one works.
Supports: WAV, FLAC, MP3, OGG
"""

import numpy as np
import os


def load_audio(path: str):
    """
    Load any audio file → (sample_rate: int, data: np.float64 1-D array mono)
    Tries backends in order: soundfile → librosa → torchaudio (sox) → scipy (wav only)
    """
    path = str(path)
    ext  = os.path.splitext(path)[1].lower()

    # ── 1. soundfile (best for FLAC, WAV, OGG) ───────────────────────────
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float64", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        return sr, data.astype(np.float64)
    except Exception as e1:
        pass

    # ── 2. librosa ────────────────────────────────────────────────────────
    try:
        import librosa
        data, sr = librosa.load(path, sr=None, mono=True, dtype=np.float64)
        return sr, data
    except Exception as e2:
        pass

    # ── 3. torchaudio with sox backend explicitly ─────────────────────────
    try:
        import torchaudio
        torchaudio.set_audio_backend("sox_io")
        waveform, sr = torchaudio.load(path)
        data = waveform.mean(0).numpy().astype(np.float64)
        return sr, data
    except Exception as e3:
        pass

    # ── 4. torchaudio default (whatever works) ────────────────────────────
    try:
        import torchaudio
        waveform, sr = torchaudio.load(path)
        data = waveform.mean(0).numpy().astype(np.float64)
        return sr, data
    except Exception as e4:
        pass

    # ── 5. scipy (WAV only fallback) ──────────────────────────────────────
    if ext == ".wav":
        try:
            import scipy.io.wavfile as wav
            sr, data = wav.read(path)
            if data.ndim == 2:
                data = data.mean(axis=1)
            data = data.astype(np.float64)
            if data.max() > 1.0:
                data = data / 32768.0
            return sr, data
        except Exception as e5:
            pass

    raise RuntimeError(
        f"Could not load audio file: {path}\n"
        "Install soundfile:  pip install soundfile\n"
        "or librosa:         pip install librosa"
    )
