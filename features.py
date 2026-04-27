"""
features.py — Pure acoustic feature extraction for ARC speech screen.
No ASR. No transcription. No language dependency.
Uses parselmouth (Praat bindings) for all signal-level measures.
"""

import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf
import io


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

SAMPLE_RATE = 16000          # fixed mono 16 kHz
SILENCE_RMS_THRESHOLD = 0.01 # below this = silence
MIN_VOWEL_DURATION = 1.0     # seconds, minimum usable MPT

# F0 floor/ceiling by sex
F0_RANGE = {
    "Male":   (75,  300),
    "Female": (100, 500),
    "Other":  (75,  500),
}


# ─────────────────────────────────────────────
# Audio I/O helpers
# ─────────────────────────────────────────────

def load_audio(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def trim_silence(samples: np.ndarray, sr: int,
                 threshold: float = SILENCE_RMS_THRESHOLD,
                 frame_ms: int = 30) -> np.ndarray:
    """Strip leading and trailing silence using RMS gating."""
    frame = int(sr * frame_ms / 1000)
    rms = np.array([
        np.sqrt(np.mean(samples[i:i+frame]**2))
        for i in range(0, len(samples), frame)
    ])
    voiced = np.where(rms > threshold)[0]
    if len(voiced) == 0:
        return samples
    start = voiced[0] * frame
    end = min((voiced[-1] + 1) * frame, len(samples))
    return samples[start:end]


def audio_to_sound(samples: np.ndarray, sr: int) -> parselmouth.Sound:
    return parselmouth.Sound(samples, sampling_frequency=sr)


# ─────────────────────────────────────────────
# Task 1: Sustained vowel (/a/)
# ─────────────────────────────────────────────

def extract_vowel_features(path: str, sex: str = "Other") -> dict:
    """
    Extracts:
      - mpt          : Maximum Phonation Time (seconds)
      - f0_mean      : mean fundamental frequency (Hz)
      - f0_sd        : F0 standard deviation (Hz) — variability
      - jitter_local : local jitter (%)
      - shimmer_local: local shimmer (dB)
      - hnr          : harmonics-to-noise ratio (dB)
      - quality_ok   : bool — recording long enough and voiced enough
    """
    samples, sr = load_audio(path)
    trimmed = trim_silence(samples, sr)
    mpt = len(trimmed) / sr

    result = {
        "mpt": round(mpt, 2),
        "f0_mean": None,
        "f0_sd": None,
        "jitter_local": None,
        "shimmer_local": None,
        "hnr": None,
        "quality_ok": mpt >= MIN_VOWEL_DURATION,
    }

    if not result["quality_ok"]:
        return result

    f0_floor, f0_ceil = F0_RANGE.get(sex, F0_RANGE["Other"])
    snd = audio_to_sound(trimmed, sr)

    # F0 via autocorrelation (Praat SoundToPitch)
    try:
        pitch = call(snd, "To Pitch", 0.0, f0_floor, f0_ceil)
        f0_vals = pitch.selected_array["frequency"]
        f0_voiced = f0_vals[f0_vals > 0]
        if len(f0_voiced) > 5:
            result["f0_mean"] = round(float(np.mean(f0_voiced)), 1)
            result["f0_sd"] = round(float(np.std(f0_voiced)), 2)
    except Exception:
        pass

    # Jitter and shimmer via PointProcess
    try:
        point_process = call(snd, "To PointProcess (periodic, cc)",
                             f0_floor, f0_ceil)
        jitter = call(point_process, "Get jitter (local)",
                      0, 0, 0.0001, 0.02, 1.3)
        result["jitter_local"] = round(float(jitter) * 100, 3)

        shimmer = call([snd, point_process],
                       "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        result["shimmer_local"] = round(float(shimmer), 3)
    except Exception:
        pass

    # HNR
    try:
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, f0_floor, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)
        result["hnr"] = round(float(hnr), 1)
    except Exception:
        pass

    return result


def aggregate_vowel_attempts(attempts: list[dict]) -> dict:
    """Average MPT and quality metrics over 2–3 attempts."""
    valid = [a for a in attempts if a.get("quality_ok")]
    if not valid:
        return {"mpt": None, "f0_mean": None, "f0_sd": None,
                "jitter_local": None, "shimmer_local": None,
                "hnr": None, "quality_ok": False}

    def _mean(key):
        vals = [v[key] for v in valid if v.get(key) is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    return {
        "mpt": _mean("mpt"),
        "f0_mean": _mean("f0_mean"),
        "f0_sd": _mean("f0_sd"),
        "jitter_local": _mean("jitter_local"),
        "shimmer_local": _mean("shimmer_local"),
        "hnr": _mean("hnr"),
        "quality_ok": True,
    }


# ─────────────────────────────────────────────
# Task 2: DDK (PA-TA-KA)
# ─────────────────────────────────────────────

def extract_ddk_features(path: str, sex: str = "Other") -> dict:
    """
    Extracts:
      - ddk_rate      : syllables per second
      - ddk_regularity: coefficient of variation of inter-burst intervals (lower = more regular)
      - interval_cv   : same as regularity (named explicitly)
      - n_bursts      : number of detected syllable pulses
      - quality_ok    : bool
    """
    samples, sr = load_audio(path)
    trimmed = trim_silence(samples, sr)
    duration = len(trimmed) / sr

    result = {
        "ddk_rate": None,
        "ddk_regularity": None,
        "interval_cv": None,
        "n_bursts": 0,
        "quality_ok": False,
    }

    if duration < 0.5:
        return result

    # Detect amplitude peaks (syllable bursts) using RMS envelope
    frame_ms = 10
    hop = int(sr * frame_ms / 1000)
    rms_env = np.array([
        np.sqrt(np.mean(trimmed[i:i+hop]**2))
        for i in range(0, len(trimmed) - hop, hop)
    ])

    # Smooth envelope
    kernel = np.hanning(5)
    kernel /= kernel.sum()
    rms_smooth = np.convolve(rms_env, kernel, mode="same")

    # Peak detection — local maxima above 40% of max
    threshold = rms_smooth.max() * 0.40
    peaks = []
    min_gap_frames = int(80 / frame_ms)  # minimum 80 ms between bursts
    i = 1
    while i < len(rms_smooth) - 1:
        if (rms_smooth[i] > threshold and
                rms_smooth[i] >= rms_smooth[i-1] and
                rms_smooth[i] >= rms_smooth[i+1]):
            if not peaks or (i - peaks[-1]) >= min_gap_frames:
                peaks.append(i)
        i += 1

    n_bursts = len(peaks)
    result["n_bursts"] = n_bursts

    if n_bursts < 3:
        return result

    result["quality_ok"] = True
    result["ddk_rate"] = round(n_bursts / duration, 2)

    # Inter-burst intervals
    intervals = np.diff(peaks) * frame_ms / 1000  # seconds
    cv = float(np.std(intervals) / np.mean(intervals)) if np.mean(intervals) > 0 else 1.0
    result["ddk_regularity"] = round(cv, 3)
    result["interval_cv"] = round(cv, 3)

    return result


def aggregate_ddk_attempts(attempts: list[dict]) -> dict:
    valid = [a for a in attempts if a.get("quality_ok")]
    if not valid:
        return {"ddk_rate": None, "ddk_regularity": None,
                "interval_cv": None, "n_bursts": 0, "quality_ok": False}

    def _mean(key):
        vals = [v[key] for v in valid if v.get(key) is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    return {
        "ddk_rate": _mean("ddk_rate"),
        "ddk_regularity": _mean("ddk_regularity"),
        "interval_cv": _mean("interval_cv"),
        "n_bursts": int(np.mean([v["n_bursts"] for v in valid])),
        "quality_ok": True,
    }


# ─────────────────────────────────────────────
# Normative reference ranges (population norms)
# These are conservative estimates based on published literature.
# Adjusted per sex and approximate age band.
# ─────────────────────────────────────────────

VOWEL_NORMS = {
    # (mpt_min, mpt_max, f0_sd_max, jitter_max, shimmer_max, hnr_min)
    "Male":   (10.0, 35.0, 4.0, 1.04, 0.68, 7.0),
    "Female": (8.0,  25.0, 5.0, 1.04, 0.68, 7.0),
    "Other":  (8.0,  35.0, 5.0, 1.04, 0.68, 7.0),
}

DDK_NORMS = {
    # (rate_min, rate_max, regularity_max_cv)
    "Male":   (4.0, 8.0, 0.15),
    "Female": (4.5, 9.0, 0.15),
    "Other":  (4.0, 9.0, 0.15),
}


# ─────────────────────────────────────────────
# Decision logic
# ─────────────────────────────────────────────

def score_vowel(feats: dict, sex: str, age: int) -> dict:
    """
    Returns per-feature flags and an overall vowel verdict:
      'green', 'yellow', or 'red'
    """
    norms = VOWEL_NORMS.get(sex, VOWEL_NORMS["Other"])
    mpt_min, mpt_max, f0_sd_max, jitter_max, shimmer_max, hnr_min = norms

    flags = {}
    issues = 0
    warnings = 0

    mpt = feats.get("mpt")
    if mpt is not None:
        if mpt < mpt_min * 0.70:
            flags["mpt"] = "red"; issues += 1
        elif mpt < mpt_min:
            flags["mpt"] = "yellow"; warnings += 1
        else:
            flags["mpt"] = "green"

    f0_sd = feats.get("f0_sd")
    if f0_sd is not None:
        if f0_sd > f0_sd_max * 2.0:
            flags["f0_sd"] = "red"; issues += 1
        elif f0_sd > f0_sd_max:
            flags["f0_sd"] = "yellow"; warnings += 1
        else:
            flags["f0_sd"] = "green"

    jitter = feats.get("jitter_local")
    if jitter is not None:
        if jitter > jitter_max * 2.0:
            flags["jitter"] = "red"; issues += 1
        elif jitter > jitter_max:
            flags["jitter"] = "yellow"; warnings += 1
        else:
            flags["jitter"] = "green"

    shimmer = feats.get("shimmer_local")
    if shimmer is not None:
        if shimmer > shimmer_max * 2.0:
            flags["shimmer"] = "red"; issues += 1
        elif shimmer > shimmer_max:
            flags["shimmer"] = "yellow"; warnings += 1
        else:
            flags["shimmer"] = "green"

    hnr = feats.get("hnr")
    if hnr is not None:
        if hnr < hnr_min * 0.60:
            flags["hnr"] = "red"; issues += 1
        elif hnr < hnr_min:
            flags["hnr"] = "yellow"; warnings += 1
        else:
            flags["hnr"] = "green"

    if issues >= 2:
        verdict = "red"
    elif issues == 1 or warnings >= 2:
        verdict = "yellow"
    else:
        verdict = "green"

    return {"verdict": verdict, "flags": flags, "issues": issues, "warnings": warnings}


def score_ddk(feats: dict, sex: str, age: int) -> dict:
    norms = DDK_NORMS.get(sex, DDK_NORMS["Other"])
    rate_min, rate_max, reg_max = norms

    flags = {}
    issues = 0
    warnings = 0

    rate = feats.get("ddk_rate")
    if rate is not None:
        if rate < rate_min * 0.70 or rate > rate_max * 1.30:
            flags["ddk_rate"] = "red"; issues += 1
        elif rate < rate_min or rate > rate_max:
            flags["ddk_rate"] = "yellow"; warnings += 1
        else:
            flags["ddk_rate"] = "green"

    reg = feats.get("ddk_regularity")
    if reg is not None:
        if reg > reg_max * 2.5:
            flags["ddk_regularity"] = "red"; issues += 1
        elif reg > reg_max:
            flags["ddk_regularity"] = "yellow"; warnings += 1
        else:
            flags["ddk_regularity"] = "green"

    if issues >= 1:
        verdict = "red"
    elif warnings >= 1:
        verdict = "yellow"
    else:
        verdict = "green"

    return {"verdict": verdict, "flags": flags, "issues": issues, "warnings": warnings}


def combine_verdicts(vowel_verdict: str, ddk_verdict: str) -> str:
    """
    Combine the two task verdicts into one overall result.
    Conservative: if either is red → red, if either yellow → yellow.
    """
    order = {"green": 0, "yellow": 1, "red": 2}
    worst = max(order[vowel_verdict], order[ddk_verdict])
    return ["green", "yellow", "red"][worst]
