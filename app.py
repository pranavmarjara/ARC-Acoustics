"""
app.py — ARC Speech Screen
Minimal two-task acoustic speech screening tool.
Task 1: Sustained vowel /a/ → MPT, F0, jitter, shimmer, HNR
Task 2: DDK (PA-TA-KA) → rate, regularity, interval CV

No ASR. No transcription. No disease claims. Pure acoustic.
"""

import streamlit as st
import tempfile, os, time, json
from pathlib import Path
from datetime import datetime

# ── local modules ────────────────────────────────────────────
from recorder import save_audio_bytes, validate_recording, waveform_for_display, make_session_dir
from features import (
    extract_vowel_features, aggregate_vowel_attempts,
    extract_ddk_features, aggregate_ddk_attempts,
    score_vowel, score_ddk, combine_verdicts,
)
from session_store import save_session, get_history, count_sessions
from report import build_summary, format_feature_value, verdict_color, verdict_bg, FEATURE_LABELS, DISCLAIMER


# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="ARC Speech Screen",
    page_icon="🎙",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.arc-wordmark {
    font-family: 'DM Serif Display', Georgia, serif;
    font-size: 2rem;
    color: #2a5c45;
    letter-spacing: -0.02em;
    margin-bottom: 0.1rem;
}
.arc-tagline {
    font-size: 0.72rem;
    color: #9a9a9a;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 2.5rem;
}
.arc-section-title {
    font-family: 'DM Serif Display', Georgia, serif;
    font-size: 1.4rem;
    color: #1a1a1a;
    margin-bottom: 0.25rem;
}
.arc-instruction {
    background: #f7f5f0;
    border-left: 3px solid #2a5c45;
    border-radius: 0 8px 8px 0;
    padding: 0.85rem 1.1rem;
    font-size: 1.05rem;
    color: #1a1a1a;
    line-height: 1.5;
    margin-bottom: 1.2rem;
}
.arc-rest {
    background: #f0f4f1;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    font-size: 0.9rem;
    color: #2a5c45;
    text-align: center;
    margin-bottom: 1rem;
}
.arc-status {
    font-size: 0.82rem;
    color: #6b6b6b;
    text-align: center;
    min-height: 1.2em;
    margin: 0.4rem 0 0.8rem 0;
}

/* verdict blocks */
.verdict-green  { background:#eaf4ee; border:1px solid rgba(45,106,79,0.2);  border-radius:10px; padding:1.2rem 1.4rem; }
.verdict-yellow { background:#fef8ec; border:1px solid rgba(181,119,13,0.2); border-radius:10px; padding:1.2rem 1.4rem; }
.verdict-red    { background:#fdeaea; border:1px solid rgba(181,42,42,0.2);  border-radius:10px; padding:1.2rem 1.4rem; }

.verdict-label-green  { font-size:0.72rem; font-weight:500; letter-spacing:0.08em; text-transform:uppercase; color:#2d6a4f; margin-bottom:0.2rem; }
.verdict-label-yellow { font-size:0.72rem; font-weight:500; letter-spacing:0.08em; text-transform:uppercase; color:#b5770d; margin-bottom:0.2rem; }
.verdict-label-red    { font-size:0.72rem; font-weight:500; letter-spacing:0.08em; text-transform:uppercase; color:#b52a2a; margin-bottom:0.2rem; }

.verdict-text { font-size:0.95rem; color:#1a1a1a; line-height:1.6; }

.detail-row { display:flex; justify-content:space-between; padding:0.45rem 0; border-bottom:1px solid #f0ede8; font-size:0.88rem; }
.detail-label { color:#6b6b6b; }
.detail-value { font-weight:500; color:#1a1a1a; }
.flag-green  { color:#2d6a4f; }
.flag-yellow { color:#b5770d; }
.flag-red    { color:#b52a2a; }

.report-meta-row { display:flex; gap:1.5rem; font-size:0.8rem; color:#9a9a9a; margin-top:0.2rem; }
.report-name { font-family:'DM Serif Display',Georgia,serif; font-size:1.5rem; color:#1a1a1a; }
.section-divider { border:none; border-top:1px solid #ede9e2; margin:1.2rem 0; }

.disclaimer-text {
    font-size:0.75rem; color:#aaa; line-height:1.6;
    border-top:1px solid #ede9e2; padding-top:0.8rem; margin-top:1rem;
}

/* hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2.5rem; padding-bottom: 2rem; max-width: 600px; }

/* Attempt dots */
.dot-row { display:flex; gap:8px; margin-bottom:1rem; }
.dot { width:10px; height:10px; border-radius:50%; }
.dot-empty  { background:#e0ddd8; }
.dot-active { background:#2a5c45; opacity:0.5; }
.dot-done   { background:#2a5c45; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# State initialisation
# ─────────────────────────────────────────────

def init_state():
    defaults = {
        "screen": "entry",          # entry → task1 → task2 → analysing → result
        "patient_id": "",
        "age": None,
        "sex": "Male",
        "session_dir": None,

        # Task 1 state
        "vowel_attempts": [],       # list of feature dicts per attempt
        "vowel_audio_paths": [],
        "vowel_attempt_n": 0,
        "vowel_done": False,

        # Task 2 state
        "ddk_attempts": [],
        "ddk_audio_paths": [],
        "ddk_attempt_n": 0,
        "ddk_done": False,

        # Results
        "vowel_feats": None,
        "ddk_feats": None,
        "vowel_score": None,
        "ddk_score": None,
        "overall_verdict": None,
        "session_id": None,
        "summary": None,
        "show_detail": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def go(screen: str):
    st.session_state.screen = screen
    st.rerun()


def render_waveform_bars(bars: list[float], color="#2a5c45"):
    n = len(bars)
    bar_html = "".join(
        f'<div style="width:{max(2,420//n-1)}px;height:{max(4,int(b*52))}px;'
        f'background:{color};border-radius:2px;opacity:{0.4+b*0.6:.2f}"></div>'
        for b in bars
    )
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:2px;'
        f'background:#f7f5f0;border-radius:8px;padding:10px 12px;'
        f'min-height:72px;justify-content:center">{bar_html}</div>',
        unsafe_allow_html=True,
    )


def render_attempt_dots(total: int, done: int, current: int):
    dots = ""
    for i in range(total):
        if i < done:
            cls = "dot dot-done"
        elif i == current:
            cls = "dot dot-active"
        else:
            cls = "dot dot-empty"
        dots += f'<div class="{cls}"></div>'
    st.markdown(f'<div class="dot-row">{dots}</div>', unsafe_allow_html=True)


def render_verdict_block(verdict: str, label: str, text: str):
    st.markdown(f"""
    <div class="verdict-{verdict}">
      <div class="verdict-label-{verdict}">{label}</div>
      <div class="verdict-text">{text}</div>
    </div>
    """, unsafe_allow_html=True)


TOTAL_ATTEMPTS = 2   # per task


# ─────────────────────────────────────────────
# Screen: Entry
# ─────────────────────────────────────────────

def screen_entry():
    st.markdown('<div class="arc-wordmark">arc</div>', unsafe_allow_html=True)
    st.markdown('<div class="arc-tagline">Speech Screen · Acoustic only</div>', unsafe_allow_html=True)

    with st.form("entry_form", border=False):
        name = st.text_input("Name or Patient ID", placeholder="e.g. John S.")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=110, value=45, step=1)
        with col2:
            sex = st.selectbox("Sex", ["Male", "Female", "Other"])

        submitted = st.form_submit_button("Begin Test →", use_container_width=True)

    if submitted:
        if not name.strip():
            st.error("Please enter a name or patient ID.")
            return
        st.session_state.patient_id = name.strip()
        st.session_state.age = int(age)
        st.session_state.sex = sex
        st.session_state.session_dir = str(make_session_dir(name.strip()))
        go("task1")

    # Session history link
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("View previous sessions", type="secondary"):
        go("history")


# ─────────────────────────────────────────────
# Screen: Task 1 — Sustained vowel
# ─────────────────────────────────────────────

def screen_task1():
    st.markdown('<div class="arc-section-title">Task 1 — Sustained vowel</div>', unsafe_allow_html=True)
    st.caption("1 of 2")
    st.markdown("---")

    attempt_n = st.session_state.vowel_attempt_n
    done_n = len(st.session_state.vowel_attempts)

    render_attempt_dots(TOTAL_ATTEMPTS, done_n, attempt_n if done_n < TOTAL_ATTEMPTS else -1)

    if done_n >= TOTAL_ATTEMPTS:
        # All attempts done → proceed
        st.success("Task 1 complete. Proceeding to Task 2…")
        time.sleep(1.2)
        st.session_state.vowel_done = True
        go("task2")
        return

    st.markdown(
        '<div class="arc-instruction">'
        'Take a deep breath, then say <strong>AAAAA</strong> for as long as you comfortably can.'
        '</div>',
        unsafe_allow_html=True,
    )

    if attempt_n > 0:
        st.markdown('<div class="arc-rest">Good. Take a short breath and relax before the next attempt.</div>', unsafe_allow_html=True)

    audio_input = st.audio_input(
        f"Attempt {attempt_n + 1} of {TOTAL_ATTEMPTS}",
        key=f"vowel_audio_{attempt_n}",
    )

    if audio_input is not None:
        # Save to disk
        out_path = os.path.join(
            st.session_state.session_dir, f"vowel_attempt_{attempt_n+1}.wav"
        )
        save_audio_bytes(audio_input.getvalue(), out_path)

        # Validate
        vcheck = validate_recording(out_path, min_duration=0.8)
        if not vcheck["ok"]:
            st.warning(f"Recording issue: {vcheck['reason']}. Please try again.")
            return

        # Show waveform
        bars = waveform_for_display(out_path)
        render_waveform_bars(bars)
        st.markdown(f'<div class="arc-status">Duration: {vcheck["duration"]}s</div>', unsafe_allow_html=True)

        # Extract features
        with st.spinner("Processing…"):
            feats = extract_vowel_features(out_path, sex=st.session_state.sex)

        st.session_state.vowel_attempts.append(feats)
        st.session_state.vowel_audio_paths.append(out_path)
        st.session_state.vowel_attempt_n += 1

        if not feats.get("quality_ok"):
            st.info("The recording was a bit short. Try to hold the sound for at least 2–3 seconds.")

        if st.session_state.vowel_attempt_n < TOTAL_ATTEMPTS:
            st.button("Next attempt →", on_click=lambda: st.rerun(), use_container_width=True)
        else:
            st.session_state.vowel_done = True
            st.rerun()


# ─────────────────────────────────────────────
# Screen: Task 2 — DDK (PA-TA-KA)
# ─────────────────────────────────────────────

def screen_task2():
    st.markdown('<div class="arc-section-title">Task 2 — PA-TA-KA</div>', unsafe_allow_html=True)
    st.caption("2 of 2")
    st.markdown("---")

    attempt_n = st.session_state.ddk_attempt_n
    done_n = len(st.session_state.ddk_attempts)

    render_attempt_dots(TOTAL_ATTEMPTS, done_n, attempt_n if done_n < TOTAL_ATTEMPTS else -1)

    if done_n >= TOTAL_ATTEMPTS:
        st.success("Task 2 complete. Analysing results…")
        time.sleep(1.0)
        go("analysing")
        return

    st.markdown(
        '<div class="arc-instruction">'
        'Say <strong>PA-TA-KA</strong> as fast and as clearly as you can, '
        'repeating it for about 5 seconds. Keep a steady rhythm.'
        '</div>',
        unsafe_allow_html=True,
    )

    if attempt_n > 0:
        st.markdown('<div class="arc-rest">Good. Rest for a moment, then go again.</div>', unsafe_allow_html=True)

    audio_input = st.audio_input(
        f"Attempt {attempt_n + 1} of {TOTAL_ATTEMPTS}",
        key=f"ddk_audio_{attempt_n}",
    )

    if audio_input is not None:
        out_path = os.path.join(
            st.session_state.session_dir, f"ddk_attempt_{attempt_n+1}.wav"
        )
        save_audio_bytes(audio_input.getvalue(), out_path)

        vcheck = validate_recording(out_path, min_duration=1.0)
        if not vcheck["ok"]:
            st.warning(f"Recording issue: {vcheck['reason']}. Please try again.")
            return

        bars = waveform_for_display(out_path)
        render_waveform_bars(bars, color="#1d5e8c")
        st.markdown(f'<div class="arc-status">Duration: {vcheck["duration"]}s</div>', unsafe_allow_html=True)

        with st.spinner("Processing…"):
            feats = extract_ddk_features(out_path, sex=st.session_state.sex)

        st.session_state.ddk_attempts.append(feats)
        st.session_state.ddk_audio_paths.append(out_path)
        st.session_state.ddk_attempt_n += 1

        if not feats.get("quality_ok"):
            st.info("Couldn't detect enough syllable pulses. Try saying PA-TA-KA faster and more clearly.")

        if st.session_state.ddk_attempt_n < TOTAL_ATTEMPTS:
            st.button("Next attempt →", on_click=lambda: st.rerun(), use_container_width=True)
        else:
            st.session_state.ddk_done = True
            st.rerun()


# ─────────────────────────────────────────────
# Screen: Analysing
# ─────────────────────────────────────────────

def screen_analysing():
    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center">
      <div style="font-family:'DM Serif Display',Georgia,serif;font-size:1.2rem;color:#1a1a1a;margin-bottom:1.5rem">
        Analysing your results
      </div>
      <div style="display:flex;align-items:center;justify-content:center;gap:6px;height:48px;margin-bottom:1.5rem">
    """ + "".join(
        f'<div style="width:5px;border-radius:3px;background:#2a5c45;'
        f'animation:wp 1.2s ease-in-out {i*0.15:.2f}s infinite;'
        f'height:28px"></div>'
        for i in range(9)
    ) + """
      </div>
    </div>
    <style>
    @keyframes wp {
      0%,100%{height:8px;opacity:.3} 50%{height:36px;opacity:1}
    }
    </style>
    """, unsafe_allow_html=True)

    # Run the actual computation
    vowel_feats = aggregate_vowel_attempts(st.session_state.vowel_attempts)
    ddk_feats = aggregate_ddk_attempts(st.session_state.ddk_attempts)

    vowel_score = score_vowel(vowel_feats, st.session_state.sex, st.session_state.age)
    ddk_score = score_ddk(ddk_feats, st.session_state.sex, st.session_state.age)
    overall = combine_verdicts(vowel_score["verdict"], ddk_score["verdict"])

    # Save to DB
    session_id = save_session(
        patient_id=st.session_state.patient_id,
        age=st.session_state.age,
        sex=st.session_state.sex,
        vowel_feats=vowel_feats,
        ddk_feats=ddk_feats,
        vowel_score=vowel_score,
        ddk_score=ddk_score,
        overall_verdict=overall,
    )

    summary = build_summary(
        patient_id=st.session_state.patient_id,
        age=st.session_state.age,
        sex=st.session_state.sex,
        vowel_feats=vowel_feats,
        ddk_feats=ddk_feats,
        vowel_score=vowel_score,
        ddk_score=ddk_score,
        overall_verdict=overall,
        session_id=session_id,
    )

    st.session_state.vowel_feats = vowel_feats
    st.session_state.ddk_feats = ddk_feats
    st.session_state.vowel_score = vowel_score
    st.session_state.ddk_score = ddk_score
    st.session_state.overall_verdict = overall
    st.session_state.session_id = session_id
    st.session_state.summary = summary

    time.sleep(2.0)
    go("result")


# ─────────────────────────────────────────────
# Screen: Result
# ─────────────────────────────────────────────

def screen_result():
    s = st.session_state.summary

    # ── Header ─────────────────────────────────
    st.markdown(f"""
    <div style="margin-bottom:1.2rem">
      <div style="font-size:0.72rem;color:#9a9a9a;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.2rem">
        ARC Speech Screen · Report
      </div>
      <div class="report-name">{s['patient_id']}</div>
      <div class="report-meta-row">
        <span>Age {s['age']}</span>
        <span>{s['sex']}</span>
        <span>{s['date']} · {s['time']}</span>
      </div>
    </div>
    <hr class="section-divider">
    """, unsafe_allow_html=True)

    # ── Verdict ────────────────────────────────
    v = s["overall_verdict"]
    label_map = {"green": "Within normal range", "yellow": "Some changes detected", "red": "Noticeable changes detected"}
    render_verdict_block(v, label_map[v], s["verdict_text"])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Detailed report toggle ──────────────────
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Detailed report", use_container_width=True):
            st.session_state.show_detail = not st.session_state.show_detail
    with col2:
        if st.button("New test", use_container_width=True):
            # Reset all task state but keep patient info
            for k in ["vowel_attempts","vowel_audio_paths","vowel_attempt_n","vowel_done",
                       "ddk_attempts","ddk_audio_paths","ddk_attempt_n","ddk_done",
                       "vowel_feats","ddk_feats","vowel_score","ddk_score",
                       "overall_verdict","session_id","summary","show_detail"]:
                if k in st.session_state:
                    del st.session_state[k]
            go("entry")

    # ── History link ────────────────────────────
    n = count_sessions(st.session_state.patient_id)
    if n > 1:
        st.caption(f"Session {n} recorded. [View history →](#)" )
        if st.button("View session history", key="hist_btn"):
            go("history")

    # ── Detail panel ────────────────────────────
    if st.session_state.get("show_detail"):
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown("**Task 1 — Sustained vowel**")

        vf = s["vowel"]["features"]
        vfl = s["vowel"]["flags"]

        detail_rows = [
            ("mpt", vf.get("mpt")),
            ("f0_sd", vf.get("f0_sd")),
            ("jitter_local", vf.get("jitter_local")),
            ("shimmer_local", vf.get("shimmer_local")),
            ("hnr", vf.get("hnr")),
        ]

        for key, val in detail_rows:
            label = FEATURE_LABELS.get(key, (key, ""))[0]
            unit_label = format_feature_value(key, val)
            flag = vfl.get(key, "green") if val is not None else "green"
            dot = "🟢" if flag=="green" else ("🟡" if flag=="yellow" else "🔴")
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f"<span style='color:#6b6b6b;font-size:0.88rem'>{dot} {label}</span>", unsafe_allow_html=True)
            with col_b:
                st.markdown(f"<span style='font-size:0.88rem;font-weight:500'>{unit_label}</span>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Task 2 — PA-TA-KA**")

        df = s["ddk"]["features"]
        dfl = s["ddk"]["flags"]

        ddk_rows = [
            ("ddk_rate", df.get("ddk_rate")),
            ("ddk_regularity", df.get("ddk_regularity")),
        ]
        for key, val in ddk_rows:
            label = FEATURE_LABELS.get(key, (key, ""))[0]
            unit_label = format_feature_value(key, val)
            flag = dfl.get(key, "green") if val is not None else "green"
            dot = "🟢" if flag=="green" else ("🟡" if flag=="yellow" else "🔴")
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f"<span style='color:#6b6b6b;font-size:0.88rem'>{dot} {label}</span>", unsafe_allow_html=True)
            with col_b:
                st.markdown(f"<span style='font-size:0.88rem;font-weight:500'>{unit_label}</span>", unsafe_allow_html=True)

        # Export JSON
        st.markdown("<br>", unsafe_allow_html=True)
        export_data = {
            "patient_id": s["patient_id"],
            "age": s["age"],
            "sex": s["sex"],
            "date": s["date"],
            "time": s["time"],
            "session_id": s["session_id"],
            "overall_verdict": s["overall_verdict"],
            "vowel_features": vf,
            "ddk_features": df,
        }
        st.download_button(
            "Download report (JSON)",
            data=json.dumps(export_data, indent=2),
            file_name=f"arc_report_{s['patient_id'].replace(' ','_')}_{s['date'].replace(' ','')}.json",
            mime="application/json",
            use_container_width=True,
        )

        st.markdown(f'<div class="disclaimer-text">{DISCLAIMER}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Screen: History
# ─────────────────────────────────────────────

def screen_history():
    st.markdown('<div class="arc-wordmark">arc</div>', unsafe_allow_html=True)
    st.markdown("**Session history**")

    pid = st.session_state.get("patient_id", "")
    if not pid:
        pid = st.text_input("Enter patient ID to look up")

    if pid:
        sessions = get_history(pid)
        if not sessions:
            st.info("No sessions found for this ID.")
        else:
            for s in sessions:
                v = s.get("overall_verdict", "green")
                dot = "🟢" if v=="green" else ("🟡" if v=="yellow" else "🔴")
                ts = s.get("timestamp","")[:16].replace("T"," ")
                col_a, col_b = st.columns([4, 1])
                with col_a:
                    st.markdown(f"**{ts}** · MPT {s.get('mpt','—')}s · DDK {s.get('ddk_rate','—')} syl/s")
                with col_b:
                    st.markdown(dot)
                st.markdown("---")

    if st.button("← Back"):
        go("entry")


# ─────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────

SCREENS = {
    "entry":     screen_entry,
    "task1":     screen_task1,
    "task2":     screen_task2,
    "analysing": screen_analysing,
    "result":    screen_result,
    "history":   screen_history,
}

current = st.session_state.get("screen", "entry")
SCREENS.get(current, screen_entry)()
