"""Shared state and inter-thread communication primitives."""

import queue
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ─────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────


@dataclass
class AudioChunk:
    """Raw audio data from microphone."""

    audio: np.ndarray  # shape (samples,) at 16kHz
    timestamp: float  # monotonic seconds at capture time


@dataclass
class VideoFrame:
    """Raw frame from webcam."""

    frame: np.ndarray  # BGR image (H, W, 3)
    timestamp: float  # monotonic seconds at capture time


@dataclass
class SpeechSegment:
    """Audio segment confirmed to contain speech (post-VAD)."""

    audio: np.ndarray  # shape (samples,)
    start_time: float  # absolute monotonic timestamp
    end_time: float


@dataclass
class AudioSegment:
    """Fully processed audio segment: transcribed + diarized."""

    text: str
    start_time: float
    end_time: float
    speaker_label: str  # pyannote label e.g. "SPEAKER_00"
    voice_embedding: Optional[np.ndarray] = None  # 256-dim
    confidence: float = 0.0


@dataclass
class FaceState:
    """State of a single tracked face in one frame."""

    face_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    face_embedding: Optional[np.ndarray] = None  # 512-dim InsightFace embedding
    mar_score: float = 0.0  # Mouth Aspect Ratio
    is_speaking: bool = False


@dataclass
class TrackedFrame:
    """Video frame with all tracked faces and their states."""

    timestamp: float
    faces: list = field(default_factory=list)  # List[FaceState]
    raw_frame: Optional[np.ndarray] = None


@dataclass
class TranscriptEntry:
    """Single speaker turn in the final transcript."""

    speaker_id: int
    speaker_name: str
    text: str
    start_time: float
    end_time: float
    confidence: float = 0.95


# ─────────────────────────────────────────
# SHARED QUEUES
# ─────────────────────────────────────────

raw_audio_queue: queue.Queue = queue.Queue(maxsize=100)
raw_video_queue: queue.Queue = queue.Queue(maxsize=30)
speech_segments_queue: queue.Queue = queue.Queue(maxsize=50)
transcribed_segments_queue: queue.Queue = queue.Queue(maxsize=50)
tracked_frames_queue: queue.Queue = queue.Queue(maxsize=30)

# Global shutdown signal
shutdown_event = threading.Event()


class AnnotatedFrameState:
    """Thread-safe holder for the latest annotated video frame with bbox overlays."""

    def __init__(self):
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def update(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame.copy()

    def get(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None


# Singleton shared annotated frame for Streamlit
annotated_frame_state = AnnotatedFrameState()
