"""
report.py — Generates the result report content.
Used both for on-screen rendering and for the exportable detailed report.
"""

from datetime import datetime


VERDICT_LABELS = {
    "green":  "Within normal range",
    "yellow": "Some changes detected",
    "red":    "Noticeable changes detected",
}

VERDICT_REASSURANCE = {
    "green": (
        "Your speech today is within the expected range based on your acoustic profile. "
        "Regular testing helps build a reliable baseline over time."
    ),
    "yellow": (
        "Some acoustic measures are slightly outside the usual range today. "
        "This may reflect temporary factors like fatigue, hydration, or background noise. "
        "Consider repeating the test tomorrow and sharing results with your care team if changes persist."
    ),
    "red": (
        "Several acoustic measures show noticeable changes compared to expected ranges. "
        "Please share this report with your doctor or speech therapist at your earliest convenience. "
        "This tool does not diagnose any condition — your clinician will interpret these findings."
    ),
}

FEATURE_LABELS = {
    "mpt":           ("Sustained phonation",        "seconds"),
    "f0_sd":         ("Pitch steadiness",           "Hz SD"),
    "jitter_local":  ("Vocal regularity (jitter)",  "%"),
    "shimmer_local": ("Amplitude regularity (shimmer)", "dB"),
    "hnr":           ("Harmonic clarity",           "dB"),
    "ddk_rate":      ("Repetition rate",            "syl/s"),
    "ddk_regularity":("Rhythm consistency",         "CV"),
}

DISCLAIMER = (
    "This report is produced by a standardised acoustic screening tool. "
    "It is not a medical diagnosis and does not detect or predict any disease. "
    "Results reflect acoustic measurements on today's recording only. "
    "Always consult a qualified clinician for medical advice."
)


def build_summary(
    patient_id: str,
    age: int,
    sex: str,
    vowel_feats: dict,
    ddk_feats: dict,
    vowel_score: dict,
    ddk_score: dict,
    overall_verdict: str,
    session_id: int = None,
) -> dict:
    """
    Returns a structured summary dict suitable for rendering or export.
    """
    now = datetime.now()
    return {
        "patient_id": patient_id,
        "age": age,
        "sex": sex,
        "date": now.strftime("%d %B %Y"),
        "time": now.strftime("%H:%M"),
        "session_id": session_id,
        "overall_verdict": overall_verdict,
        "verdict_label": VERDICT_LABELS[overall_verdict],
        "verdict_text": VERDICT_REASSURANCE[overall_verdict],
        "vowel": {
            "verdict": vowel_score.get("verdict"),
            "features": vowel_feats,
            "flags": vowel_score.get("flags", {}),
        },
        "ddk": {
            "verdict": ddk_score.get("verdict"),
            "features": ddk_feats,
            "flags": ddk_score.get("flags", {}),
        },
        "feature_labels": FEATURE_LABELS,
        "disclaimer": DISCLAIMER,
    }


def format_feature_value(key: str, val) -> str:
    if val is None:
        return "—"
    if key == "mpt":
        return f"{val:.1f} s"
    if key == "f0_sd":
        return f"{val:.1f} Hz"
    if key == "jitter_local":
        return f"{val:.2f}%"
    if key == "shimmer_local":
        return f"{val:.2f} dB"
    if key == "hnr":
        return f"{val:.1f} dB"
    if key == "ddk_rate":
        return f"{val:.1f} syl/s"
    if key == "ddk_regularity":
        return f"{val:.3f}"
    return str(val)


def verdict_color(v: str) -> str:
    return {"green": "#2d6a4f", "yellow": "#b5770d", "red": "#b52a2a"}.get(v, "#888")


def verdict_bg(v: str) -> str:
    return {"green": "#eaf4ee", "yellow": "#fef8ec", "red": "#fdeaea"}.get(v, "#f5f5f5")
