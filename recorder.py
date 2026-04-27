"""
recorder.py — Audio capture with RMS-based silence auto-stop.
Fixed: 16 kHz mono. No language dependency.
Designed for use inside Streamlit via st.audio_input or sounddevice fallback.
"""

import numpy as np
import soundfile as sf
import tempfile
import os
from pathlib import Path
from datetime import datetime


SAMPLE_RATE = 16000
CHANNELS = 1
SUBTYPE = "PCM_16"

# Silence detection config
SILENCE_THRESHOLD_RMS = 0.012   # below this = silence
SILENCE_HOLD_FRAMES = 15        # ~450ms of silence to auto-stop (at 30ms frames)
MAX_RECORDING_SECONDS = 30      # hard cap


def save_audio_bytes(audio_bytes: bytes, out_path: str) -> str:
    """
    Save raw audio bytes (from st.audio_input, which returns WAV bytes)
    to a fixed-format 16kHz mono WAV file.
    Returns the path written.
    """
    import io
    import soundfile as sf

    buf = io.BytesIO(audio_bytes)
    data, sr = sf.read(buf, dtype="float32", always_2d=False)

    # Downmix to mono if needed
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Resample to 16kHz if needed (simple decimation — good enough for 44.1→16)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(SAMPLE_RATE, sr)
        data = resample_poly(data, SAMPLE_RATE // g, sr // g)

    sf.write(out_path, data, SAMPLE_RATE, subtype=SUBTYPE)
    return out_path


def make_session_dir(patient_id: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_id = "".join(c for c in patient_id if c.isalnum() or c in "-_")[:32]
    d = Path(__file__).parent / "audio_sessions" / f"{safe_id}_{ts}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def compute_rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2))) if len(samples) > 0 else 0.0


def detect_trailing_silence(samples: np.ndarray, sr: int,
                             threshold: float = SILENCE_THRESHOLD_RMS,
                             frame_ms: int = 30) -> float:
    """
    Returns the duration in seconds of trailing silence.
    Used for UI feedback (how long since last sound).
    """
    frame = int(sr * frame_ms / 1000)
    silence_frames = 0
    for i in range(len(samples) - frame, -1, -frame):
        chunk = samples[i:i+frame]
        if compute_rms(chunk) < threshold:
            silence_frames += 1
        else:
            break
    return silence_frames * frame_ms / 1000


def validate_recording(path: str, min_duration: float = 0.5) -> dict:
    """
    Basic quality gate before feature extraction.
    Returns {"ok": bool, "reason": str, "duration": float, "peak_rms": float}
    """
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        duration = len(data) / sr
        peak_rms = compute_rms(data)

        if duration < min_duration:
            return {"ok": False, "reason": "Recording too short", "duration": duration, "peak_rms": peak_rms}
        if peak_rms < 0.005:
            return {"ok": False, "reason": "Audio level too low — check microphone", "duration": duration, "peak_rms": peak_rms}
        if peak_rms > 0.98:
            return {"ok": False, "reason": "Audio clipping detected — speak a little softer", "duration": duration, "peak_rms": peak_rms}

        return {"ok": True, "reason": "OK", "duration": round(duration, 2), "peak_rms": round(peak_rms, 4)}
    except Exception as e:
        return {"ok": False, "reason": f"Could not read audio: {e}", "duration": 0, "peak_rms": 0}


def waveform_for_display(path: str, n_bars: int = 60) -> list[float]:
    """
    Downsample audio to n_bars RMS buckets for waveform visualisation.
    Returns list of floats in [0, 1].
    """
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        chunk = len(data) // n_bars
        bars = []
        for i in range(n_bars):
            seg = data[i*chunk:(i+1)*chunk]
            bars.append(compute_rms(seg))
        peak = max(bars) if max(bars) > 0 else 1.0
        return [b / peak for b in bars]
    except Exception:
        return [0.0] * n_bars
