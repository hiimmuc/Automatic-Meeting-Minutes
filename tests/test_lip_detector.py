"""Unit tests for LipDetector MAR computation and speaking detection."""

import numpy as np
import pytest
from collections import deque

from utils.sync import FaceState, TrackedFrame


class MockConfig:
    class lip:
        mar_threshold = 0.03
        mar_window_frames = 5
        active_speaker_frames = 3


def make_landmarks_open(n=468) -> np.ndarray:
    """Simulate open mouth: upper and lower lips far apart."""
    pts = np.zeros((n, 2), dtype=np.float32)
    # Upper lip landmarks (82, 13, 312)
    for idx in [82, 13, 312]:
        pts[idx] = [320.0, 200.0]
    # Lower lip landmarks (87, 14, 317) — 30px below
    for idx in [87, 14, 317]:
        pts[idx] = [320.0, 230.0]
    # Corners (78, 308) — 100px apart
    pts[78] = [270.0, 215.0]
    pts[308] = [370.0, 215.0]
    return pts


def make_landmarks_closed(n=468) -> np.ndarray:
    """Simulate closed mouth: upper and lower lips very close."""
    pts = np.zeros((n, 2), dtype=np.float32)
    for idx in [82, 13, 312]:
        pts[idx] = [320.0, 210.0]
    for idx in [87, 14, 317]:
        pts[idx] = [320.0, 211.0]
    pts[78] = [270.0, 210.0]
    pts[308] = [370.0, 210.0]
    return pts


def test_mar_open_mouth():
    from vision.lip_detector import LipDetector
    cfg = MockConfig()
    detector = LipDetector.__new__(LipDetector)
    detector._mar_threshold = cfg.lip.mar_threshold
    detector._window = cfg.lip.mar_window_frames
    detector._active_frames = cfg.lip.active_speaker_frames
    detector._mar_history = {}

    pts = make_landmarks_open()
    mar = detector.compute_mar(pts)
    assert mar > cfg.lip.mar_threshold, f"Expected MAR > {cfg.lip.mar_threshold}, got {mar}"


def test_mar_closed_mouth():
    from vision.lip_detector import LipDetector
    cfg = MockConfig()
    detector = LipDetector.__new__(LipDetector)
    detector._mar_threshold = cfg.lip.mar_threshold
    detector._window = cfg.lip.mar_window_frames
    detector._active_frames = cfg.lip.active_speaker_frames
    detector._mar_history = {}

    pts = make_landmarks_closed()
    mar = detector.compute_mar(pts)
    assert mar <= cfg.lip.mar_threshold, f"Expected MAR <= {cfg.lip.mar_threshold}, got {mar}"


def test_is_speaking_true_after_enough_open_frames():
    from vision.lip_detector import LipDetector
    cfg = MockConfig()
    detector = LipDetector.__new__(LipDetector)
    detector._mar_threshold = cfg.lip.mar_threshold
    detector._window = cfg.lip.mar_window_frames
    detector._active_frames = cfg.lip.active_speaker_frames
    detector._mar_history = {}

    for _ in range(cfg.lip.active_speaker_frames):
        detector.is_speaking(face_id=1, mar=0.1)
    assert detector.is_speaking(face_id=1, mar=0.1)


def test_is_speaking_false_with_mostly_closed():
    from vision.lip_detector import LipDetector
    cfg = MockConfig()
    detector = LipDetector.__new__(LipDetector)
    detector._mar_threshold = cfg.lip.mar_threshold
    detector._window = cfg.lip.mar_window_frames
    detector._active_frames = cfg.lip.active_speaker_frames
    detector._mar_history = {}

    for _ in range(cfg.lip.mar_window_frames):
        detector.is_speaking(face_id=2, mar=0.005)  # all closed
    assert not detector.is_speaking(face_id=2, mar=0.005)
