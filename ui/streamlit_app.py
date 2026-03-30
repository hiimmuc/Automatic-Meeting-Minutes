"""Streamlit live meeting UI.

Entry point:
    streamlit run ui/streamlit_app.py

The app initializes the full processing pipeline on first load,
then streams the annotated webcam feed and live transcript.

Video display:
  - Green bbox  → face is currently speaking
  - Red bbox    → face is tracked but silent
  - Label shows track ID
"""

import logging
import os
import sys
import time
from datetime import timedelta

import cv2
import streamlit as st

# Add project root to path when launched from the ui/ directory
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.logger import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Meeting Minutes — Live",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def _fmt_time(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    total_s = int(seconds)
    return f"{total_s // 60:02d}:{total_s % 60:02d}"


_SPEAKER_COLORS = [
    "#00bcd4", "#4caf50", "#ffeb3b", "#e91e63",
    "#2196f3", "#ff9800", "#9c27b0", "#f44336",
]


def _speaker_color(speaker_id: int) -> str:
    return _SPEAKER_COLORS[speaker_id % len(_SPEAKER_COLORS)]


def _render_transcript(entries: list) -> str:
    lines = []
    for e in entries[-25:]:
        color = _speaker_color(e.speaker_id)
        lines.append(
            f'<span style="color:{color};font-weight:bold">{e.speaker_name}</span> '
            f'<span style="color:#888;font-size:0.8em">[{_fmt_time(e.start_time)}]</span>'
            f'&nbsp;&nbsp;<span style="color:#ccc;font-size:0.75em">'
            f'{e.confidence:.0%}</span><br>'
            f'<span style="color:#eee">{e.text}</span><br><br>'
        )
    return "".join(lines)


def _render_stats(profiles: list) -> None:
    if not profiles:
        return
    total = sum(p.total_speaking_time for p in profiles) or 1.0
    cols = st.columns(len(profiles))
    for col, p in zip(cols, profiles):
        with col:
            pct = p.total_speaking_time / total
            color = _speaker_color(p.speaker_id)
            st.markdown(
                f'<span style="color:{color};font-weight:bold">{p.speaker_name}</span>',
                unsafe_allow_html=True,
            )
            st.progress(pct, text=f"{pct:.0%}")


# ─────────────────────────────────────────
# Pipeline initialization (once per session)
# ─────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models — please wait...")
def _start_pipeline():
    """Load models and start threads. Cached so it only runs once per process."""
    # Change cwd to project root so load_config can find config.yaml
    os.chdir(_ROOT)
    from main import load_config, initialize_pipeline, start_threads

    config = load_config("config.yaml")
    components = initialize_pipeline(config)
    # Don't include terminal display when running from Streamlit
    threads = start_threads(components, include_terminal=False)
    logger.info("Pipeline ready — streaming started.")
    return components


components = _start_pipeline()
store    = components["store"]
registry = components["registry"]
config   = components["config"]


# ─────────────────────────────────────────
# Sidebar controls
# ─────────────────────────────────────────

from utils.sync import shutdown_event, annotated_frame_state

with st.sidebar:
    st.header("Controls")

    if st.button("Stop Recording", type="primary"):
        shutdown_event.set()
        st.warning("Pipeline stopped.")

    st.divider()
    st.subheader("Export")

    if st.button("Generate Meeting Minutes"):
        with st.spinner("Generating minutes via Claude..."):
            try:
                from output.minutes_generator import MinutesGenerator
                gen = MinutesGenerator(config)
                minutes = gen.generate(store, registry)
                gen.save(minutes, config.output.minutes_file)
                st.success("Minutes generated!")
                st.download_button(
                    "Download Minutes",
                    data=minutes,
                    file_name="meeting_minutes.md",
                    mime="text/markdown",
                )
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

    all_entries = store.get_all()
    if all_entries:
        txt = "\n".join(f"{e.speaker_name}: {e.text}" for e in all_entries)
        st.download_button(
            "Download Transcript",
            data=txt,
            file_name="transcript.txt",
            mime="text/plain",
        )

    st.divider()
    st.caption(
        "Green bbox = speaking  \n"
        "Red bbox = tracked, silent"
    )


# ─────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────

st.title("Meeting Minutes — Live")

col_video, col_transcript = st.columns([1, 2], gap="medium")

with col_video:
    st.subheader("Webcam Feed")
    video_ph = st.empty()

with col_transcript:
    st.subheader("Live Transcript")
    transcript_ph = st.empty()

st.divider()
stats_ph = st.empty()


# ─────────────────────────────────────────
# Streaming loop
# ─────────────────────────────────────────

REFRESH_INTERVAL = 0.1  # seconds

while not shutdown_event.is_set():
    # ── Video frame ──────────────────────────────────────────────────
    raw = annotated_frame_state.get()
    if raw is not None:
        frame_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        video_ph.image(frame_rgb, use_container_width=True)
    else:
        video_ph.info("Waiting for camera...")

    # ── Transcript ───────────────────────────────────────────────────
    entries = store.get_all()
    if entries:
        transcript_ph.markdown(
            _render_transcript(entries),
            unsafe_allow_html=True,
        )
    else:
        transcript_ph.info("Waiting for speech...")

    # ── Speaker stats ────────────────────────────────────────────────
    with stats_ph.container():
        _render_stats(registry.all_profiles())

    time.sleep(REFRESH_INTERVAL)

st.info("Recording stopped.")
