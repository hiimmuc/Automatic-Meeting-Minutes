"""Unit tests for the VAD processor using synthetic audio."""

import time
import threading
import numpy as np
import pytest

from utils import sync


class MockConfig:
    class audio:
        sample_rate = 16000
        chunk_duration_s = 3.0
        overlap_duration_s = 0.5
        vad_threshold = 0.5
        vad_min_silence_ms = 300


def make_sine(freq=440, duration=3.0, sr=16000) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.5).astype(np.float32)


def make_silence(duration=3.0, sr=16000) -> np.ndarray:
    return np.zeros(int(sr * duration), dtype=np.float32)


def test_speech_segment_emitted(monkeypatch):
    """A speech signal should produce at least one SpeechSegment."""
    # Clear queues
    while not sync.raw_audio_queue.empty():
        sync.raw_audio_queue.get_nowait()
    while not sync.speech_segments_queue.empty():
        sync.speech_segments_queue.get_nowait()

    sync.shutdown_event.clear()
    pytest.importorskip("torch", reason="torch not installed")

    from audio.vad import VADProcessor

    cfg = MockConfig()
    # Patch VAD to always report speech (avoids downloading model in tests)
    vad = VADProcessor.__new__(VADProcessor)
    vad.sample_rate = cfg.audio.sample_rate
    vad.chunk_samples = int(cfg.audio.chunk_duration_s * cfg.audio.sample_rate)
    vad.overlap_samples = int(cfg.audio.overlap_duration_s * cfg.audio.sample_rate)
    vad.stride_samples = vad.chunk_samples - vad.overlap_samples
    vad.threshold = cfg.audio.vad_threshold
    vad._buffer = np.array([], dtype=np.float32)
    vad._buffer_start_time = 0.0
    vad._contains_speech = lambda audio: True  # mock: always speech

    audio = make_sine(duration=3.5)
    chunk = sync.AudioChunk(audio=audio, timestamp=0.0)
    sync.raw_audio_queue.put(chunk)

    def run_then_stop():
        time.sleep(0.5)
        sync.shutdown_event.set()

    threading.Thread(target=run_then_stop, daemon=True).start()
    vad.run()

    assert not sync.speech_segments_queue.empty(), "Expected at least one SpeechSegment"
    seg = sync.speech_segments_queue.get_nowait()
    assert len(seg.audio) > 0


def test_silence_not_emitted(monkeypatch):
    """Silent audio should not produce any SpeechSegment."""
    while not sync.raw_audio_queue.empty():
        sync.raw_audio_queue.get_nowait()
    while not sync.speech_segments_queue.empty():
        sync.speech_segments_queue.get_nowait()

    sync.shutdown_event.clear()
    pytest.importorskip("torch", reason="torch not installed")

    from audio.vad import VADProcessor

    cfg = MockConfig()
    vad = VADProcessor.__new__(VADProcessor)
    vad.sample_rate = cfg.audio.sample_rate
    vad.chunk_samples = int(cfg.audio.chunk_duration_s * cfg.audio.sample_rate)
    vad.overlap_samples = int(cfg.audio.overlap_duration_s * cfg.audio.sample_rate)
    vad.stride_samples = vad.chunk_samples - vad.overlap_samples
    vad.threshold = cfg.audio.vad_threshold
    vad._buffer = np.array([], dtype=np.float32)
    vad._buffer_start_time = 0.0
    vad._contains_speech = lambda audio: False  # mock: always silence

    audio = make_silence(duration=3.5)
    chunk = sync.AudioChunk(audio=audio, timestamp=0.0)
    sync.raw_audio_queue.put(chunk)

    def run_then_stop():
        time.sleep(0.5)
        sync.shutdown_event.set()

    threading.Thread(target=run_then_stop, daemon=True).start()
    vad.run()

    assert sync.speech_segments_queue.empty(), "Silent audio should not emit speech segments"
