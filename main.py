"""Main orchestrator.

Exports:
  load_config()             – parse config.yaml into a _DotDict
  initialize_pipeline(cfg)  – load all models, return component dict
  start_threads(components) – launch all daemon threads, return list
  main()                    – CLI entry point

Both main.py and ui/streamlit_app.py call initialize_pipeline + start_threads.
"""

import logging
import os
import subprocess
import sys
import time
import threading
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────

class _DotDict(dict):
    """Recursive dict with dot-access."""
    def __getattr__(self, name):
        value = self.get(name)
        return _DotDict(value) if isinstance(value, dict) else value

    def __setattr__(self, name, value):
        self[name] = value


def load_config(path: str = "config.yaml") -> _DotDict:
    with open(path, encoding="utf-8") as f:
        return _DotDict(yaml.safe_load(f))


# ─────────────────────────────────────────
# Pipeline thread functions
# ─────────────────────────────────────────

def _audio_pipeline_thread(config, stt, diarizer, fusion_engine) -> None:
    """SpeechSegment → STT + Diarize → AudioSegment → fusion."""
    from utils.sync import SpeechSegment, AudioSegment, speech_segments_queue, shutdown_event

    logger.info("Audio pipeline thread started.")
    while not shutdown_event.is_set():
        try:
            segment: SpeechSegment = speech_segments_queue.get(timeout=0.5)
        except Exception:
            continue

        try:
            stt_results = stt.transcribe(segment.audio, segment.start_time)
            diar_results = diarizer.diarize(segment.audio, segment.start_time)
        except Exception as exc:
            logger.error(f"Audio processing error: {exc}")
            continue

        if not diar_results:
            combined_text = " ".join(r["text"] for r in stt_results).strip()
            if combined_text:
                fusion_engine.add_audio_segment(AudioSegment(
                    text=combined_text,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    speaker_label="SPEAKER_00",
                ))
        else:
            for diar in diar_results:
                text = " ".join(
                    r["text"] for r in stt_results
                    if r["start"] <= diar["t_end"] and r["end"] >= diar["t_start"]
                ).strip()
                if not text:
                    continue
                fusion_engine.add_audio_segment(AudioSegment(
                    text=text,
                    start_time=diar["t_start"],
                    end_time=diar["t_end"],
                    speaker_label=diar["speaker_label"],
                    voice_embedding=diar.get("voice_embedding"),
                ))

    logger.info("Audio pipeline thread stopped.")


def _video_pipeline_thread(config, lip_detector, fusion_engine) -> None:
    """TrackedFrame → LipDetector → annotated frame → fusion."""
    import cv2
    from utils.sync import (
        TrackedFrame, tracked_frames_queue, annotated_frame_state, shutdown_event
    )

    # BGR colors for bbox
    COLOR_SPEAKING    = (0, 255, 0)   # green
    COLOR_NOT_SPEAKING = (0, 0, 255)  # red

    logger.info("Video pipeline thread started.")
    while not shutdown_event.is_set():
        try:
            tracked: TrackedFrame = tracked_frames_queue.get(timeout=0.5)
        except Exception:
            continue

        try:
            if tracked.raw_frame is not None:
                annotated = tracked.raw_frame.copy()
                tracked = lip_detector.process_frame(annotated, tracked)

                for fs in tracked.faces:
                    x1, y1, x2, y2 = (int(v) for v in fs.bbox)
                    color = COLOR_SPEAKING if fs.is_speaking else COLOR_NOT_SPEAKING
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"ID:{fs.face_id}"
                    if fs.is_speaking:
                        label += " [SPEAKING]"
                    cv2.putText(
                        annotated, label, (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
                    )

                annotated_frame_state.update(annotated)

            fusion_engine.add_video_frame(tracked)
        except Exception as exc:
            logger.error(f"Video processing error: {exc}")

    logger.info("Video pipeline thread stopped.")


def _fusion_loop_thread(fusion_engine, tick_interval: float) -> None:
    from utils.sync import shutdown_event
    logger.info("Fusion loop started.")
    while not shutdown_event.is_set():
        fusion_engine.tick()
        time.sleep(tick_interval)
    logger.info("Fusion loop stopped.")


def _transcript_export_thread(store, path: str, interval: float = 5.0) -> None:
    from utils.sync import shutdown_event
    while not shutdown_event.is_set():
        try:
            store.export_json(path)
        except Exception as exc:
            logger.debug(f"Transcript export error: {exc}")
        time.sleep(interval)


def _stop_signal_watcher() -> None:
    """Watch for UI stop-signal file (written by Streamlit Stop button)."""
    from utils.sync import shutdown_event
    signal_path = "/tmp/meeting_stop_signal"
    while not shutdown_event.is_set():
        if os.path.exists(signal_path):
            logger.warning("Stop signal received from UI.")
            try:
                os.unlink(signal_path)
            except OSError:
                pass
            shutdown_event.set()
        time.sleep(1.0)


# ─────────────────────────────────────────
# Public API (used by both main & streamlit)
# ─────────────────────────────────────────

def initialize_pipeline(config: _DotDict) -> dict:
    """Load all ML models and create pipeline components.

    Returns a dict with keys:
      store, registry, audio_capture, video_capture, vad, stt, diarizer,
      face_tracker, lip_detector, fusion, terminal
    """
    from utils import gpu_utils
    gpu_utils.log_gpu_info()

    if os.environ.get("HF_TOKEN"):
        config["local"]["hf_token"] = os.environ["HF_TOKEN"]

    from capture.audio_capture import AudioCapture
    from capture.video_capture import VideoCapture
    from audio.vad import VADProcessor
    from audio.stt import STTEngine
    from audio.diarization import DiarizationEngine
    from vision.face_tracker import FaceTracker
    from vision.lip_detector import LipDetector
    from fusion.speaker_profile import SpeakerRegistry
    from fusion.fusion_engine import FusionEngine
    from output.transcript_store import TranscriptStore
    from output.terminal_display import TerminalDisplay

    logger.info("Loading models — this may take a minute...")
    store    = TranscriptStore()
    registry = SpeakerRegistry()

    return {
        "config":        config,
        "store":         store,
        "registry":      registry,
        "audio_capture": AudioCapture(config),
        "video_capture": VideoCapture(config),
        "vad":           VADProcessor(config),
        "stt":           STTEngine(config),
        "diarizer":      DiarizationEngine(config),
        "face_tracker":  FaceTracker(config),
        "lip_detector":  LipDetector(config),
        "fusion":        FusionEngine(config, registry, store),
        "terminal":      TerminalDisplay(store, registry,
                             refresh_per_second=config.output.terminal_refresh_rate),
    }


def start_threads(components: dict, include_terminal: bool = True) -> list:
    """Launch all pipeline daemon threads and return them."""
    c = components
    config = c["config"]

    threads = [
        threading.Thread(target=c["audio_capture"].run, name="AudioCapture", daemon=True),
        threading.Thread(target=c["video_capture"].run,  name="VideoCapture", daemon=True),
        threading.Thread(target=c["vad"].run,            name="VAD",          daemon=True),
        threading.Thread(
            target=c["face_tracker"].run, name="FaceTracker", daemon=True,
        ),
        threading.Thread(
            target=_audio_pipeline_thread,
            args=(config, c["stt"], c["diarizer"], c["fusion"]),
            name="AudioPipeline", daemon=True,
        ),
        threading.Thread(
            target=_video_pipeline_thread,
            args=(config, c["lip_detector"], c["fusion"]),
            name="VideoPipeline", daemon=True,
        ),
        threading.Thread(
            target=_fusion_loop_thread,
            args=(c["fusion"], config.fusion.tick_interval_s),
            name="FusionLoop", daemon=True,
        ),
        threading.Thread(
            target=_transcript_export_thread,
            args=(c["store"], config.output.transcript_file),
            name="TranscriptExport", daemon=True,
        ),
        threading.Thread(target=_stop_signal_watcher, name="StopWatcher", daemon=True),
    ]
    if include_terminal:
        threads.append(
            threading.Thread(target=c["terminal"].run, name="TerminalDisplay", daemon=True)
        )

    for t in threads:
        t.start()
        logger.info(f"  Thread started: {t.name}")

    return threads


# ─────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────

def main() -> None:
    from utils.logger import setup_logging
    setup_logging()
    from utils.sync import shutdown_event

    config = load_config("config.yaml")
    components = initialize_pipeline(config)

    logger.info("Starting all threads...")
    start_threads(components, include_terminal=True)

    # Launch Streamlit as a subprocess
    streamlit_proc: Optional[subprocess.Popen] = None
    try:
        env = {**os.environ, "TRANSCRIPT_PATH": config.output.transcript_file}
        streamlit_proc = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run",
             "ui/streamlit_app.py", "--server.headless", "true",
             "--server.port", str(config.output.streamlit_port)],
            env=env,
        )
        logger.info(f"Streamlit UI → http://localhost:{config.output.streamlit_port}")
    except Exception as exc:
        logger.warning(f"Could not launch Streamlit: {exc}")

    logger.info("Recording started — press Ctrl+C to stop.")
    try:
        while not shutdown_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.warning("Keyboard interrupt — stopping...")
        shutdown_event.set()

    if streamlit_proc:
        streamlit_proc.terminate()

    logger.info("Exporting final transcript...")
    components["store"].export_json(config.output.transcript_file)
    components["store"].export_markdown(
        config.output.transcript_file.replace(".json", ".md"),
        components["registry"],
    )

    try:
        answer = input("\nGenerate meeting minutes with Claude? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"

    if answer == "y":
        try:
            from output.minutes_generator import MinutesGenerator
            gen = MinutesGenerator(config)
            minutes = gen.generate(components["store"], components["registry"])
            gen.save(minutes, config.output.minutes_file)
            logger.info(f"Minutes saved to {config.output.minutes_file}")
        except Exception as exc:
            logger.error(f"Minutes generation failed: {exc}")

    logger.info("Meeting recorder stopped.")


if __name__ == "__main__":
    main()
