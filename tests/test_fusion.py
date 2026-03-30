"""Unit tests for FusionEngine speaker resolution logic."""

import time
import numpy as np
import pytest

from utils.sync import AudioSegment, FaceState, TrackedFrame, TranscriptEntry
from fusion.speaker_profile import SpeakerRegistry
from output.transcript_store import TranscriptStore


class MockFusionConfig:
    class fusion:
        tick_interval_s = 0.1
        audio_weight = 0.5
        lip_weight = 0.3
        face_embed_weight = 0.2
        voice_similarity_threshold = 0.85
        face_similarity_threshold = 0.60
        new_speaker_cooldown_s = 0.0  # no cooldown in tests


class MockConfig(MockFusionConfig):
    pass


def random_embed(dim=256, seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def make_audio_segment(text="hello world", t_start=0.0, t_end=3.0, embed=None) -> AudioSegment:
    return AudioSegment(
        text=text,
        start_time=t_start,
        end_time=t_end,
        speaker_label="SPEAKER_00",
        voice_embedding=embed,
    )


def make_tracked_frame(t: float, is_speaking: bool = True, face_embed=None) -> TrackedFrame:
    fs = FaceState(
        face_id=1,
        bbox=np.array([0, 0, 100, 100], dtype=float),
        face_embedding=face_embed,
        mar_score=0.1 if is_speaking else 0.0,
        is_speaking=is_speaking,
    )
    return TrackedFrame(timestamp=t, faces=[fs])


def test_new_speaker_created():
    from fusion.fusion_engine import FusionEngine
    cfg = MockConfig()
    registry = SpeakerRegistry()
    store = TranscriptStore()
    engine = FusionEngine(cfg, registry, store)

    embed = random_embed(seed=0)
    seg = make_audio_segment(embed=embed)
    engine.add_audio_segment(seg)
    engine.tick()

    assert store.count() == 1
    entry = store.get_all()[0]
    assert entry.speaker_name == "Speaker_1"
    assert len(registry.all_profiles()) == 1


def test_same_speaker_recognized():
    from fusion.fusion_engine import FusionEngine
    cfg = MockConfig()
    registry = SpeakerRegistry()
    store = TranscriptStore()
    engine = FusionEngine(cfg, registry, store)

    embed = random_embed(seed=1)
    # First segment — creates speaker
    seg1 = make_audio_segment(text="first utterance", embed=embed)
    engine.add_audio_segment(seg1)
    engine.tick()

    # Second segment — same speaker
    noisy = embed + np.random.default_rng(42).standard_normal(256).astype(np.float32) * 0.01
    noisy /= np.linalg.norm(noisy)
    seg2 = make_audio_segment(text="second utterance", t_start=5.0, t_end=8.0, embed=noisy)
    engine.add_audio_segment(seg2)
    engine.tick()

    entries = store.get_all()
    assert len(entries) == 2
    assert entries[0].speaker_id == entries[1].speaker_id


def test_lip_sync_boosts_confidence():
    from fusion.fusion_engine import FusionEngine
    cfg = MockConfig()
    registry = SpeakerRegistry()
    store = TranscriptStore()
    engine = FusionEngine(cfg, registry, store)

    embed = random_embed(seed=2)
    # Add a frame with active speaking
    frame = make_tracked_frame(t=1.5, is_speaking=True)
    engine.add_video_frame(frame)

    seg = make_audio_segment(text="lip sync test", t_start=0.0, t_end=3.0, embed=embed)
    engine.add_audio_segment(seg)
    engine.tick()

    assert store.count() == 1
    entry = store.get_all()[0]
    # With lip score = 1.0 and audio weight, confidence should be decent
    assert entry.confidence > 0.0
