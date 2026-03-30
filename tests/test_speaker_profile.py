"""Unit tests for SpeakerProfile and SpeakerRegistry."""

import numpy as np
import pytest
import time

from fusion.speaker_profile import SpeakerProfile, SpeakerRegistry, cosine_similarity


def random_embed(dim=256, seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_cosine_similarity_identical():
    v = random_embed(seed=0)
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-5


def test_cosine_similarity_orthogonal():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine_similarity(a, b)) < 1e-5


def test_running_average_voice_embedding():
    profile = SpeakerProfile(speaker_id=1, speaker_name="Speaker_1")
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    profile.update_voice_embedding(e1)
    profile.update_voice_embedding(e2)
    expected = (e1 + e2) / 2
    np.testing.assert_allclose(profile.mean_voice_embedding(), expected, atol=1e-6)


def test_registry_create_and_find():
    registry = SpeakerRegistry()
    embed = random_embed(seed=42)
    p = registry.create_new(timestamp=0.0, voice_embed=embed)
    assert p.speaker_name == "Speaker_1"

    found = registry.find_by_voice(embed, threshold=0.9)
    assert found is not None
    assert found.speaker_id == p.speaker_id


def test_registry_no_match_below_threshold():
    registry = SpeakerRegistry()
    e1 = random_embed(seed=1)
    registry.create_new(timestamp=0.0, voice_embed=e1)

    unrelated = random_embed(seed=99)
    found = registry.find_by_voice(unrelated, threshold=0.99)
    assert found is None


def test_registry_distinct_speakers():
    registry = SpeakerRegistry()
    e1 = random_embed(seed=10)
    e2 = -random_embed(seed=10)  # opposite direction
    registry.create_new(timestamp=0.0, voice_embed=e1)
    p2 = registry.create_new(timestamp=1.0, voice_embed=e2)

    found = registry.find_by_voice(e2, threshold=0.5)
    assert found is not None
    assert found.speaker_id == p2.speaker_id


def test_registry_update_stats():
    registry = SpeakerRegistry()
    embed = random_embed(seed=5)
    p = registry.create_new(timestamp=0.0, voice_embed=embed)
    registry.update(p, timestamp=5.0, duration=5.0, words=10)
    assert p.total_speaking_time == 5.0
    assert p.word_count == 10
