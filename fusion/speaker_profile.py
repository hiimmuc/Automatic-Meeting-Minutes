"""Speaker profile data model and registry.

Maintains cumulative identity for each discovered speaker across the meeting.
"""

import logging
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-8:
        return 0.0
    return float(np.dot(a, b) / norm)


@dataclass
class SpeakerProfile:
    """Cumulative identity record for one speaker."""

    speaker_id: int
    speaker_name: str

    # Running average embeddings (avoids storing all vectors)
    _mean_voice_embed: Optional[np.ndarray] = field(default=None, repr=False)
    _mean_face_embed: Optional[np.ndarray] = field(default=None, repr=False)
    _voice_count: int = 0
    _face_count: int = 0

    face_ids: set = field(default_factory=set)
    total_speaking_time: float = 0.0
    word_count: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0

    def mean_voice_embedding(self) -> Optional[np.ndarray]:
        return self._mean_voice_embed

    def mean_face_embedding(self) -> Optional[np.ndarray]:
        return self._mean_face_embed

    def update_voice_embedding(self, embed: np.ndarray) -> None:
        """Update running average of voice embeddings."""
        if self._mean_voice_embed is None:
            self._mean_voice_embed = embed.copy()
            self._voice_count = 1
        else:
            n = self._voice_count
            self._mean_voice_embed = (self._mean_voice_embed * n + embed) / (n + 1)
            self._voice_count += 1

    def update_face_embedding(self, embed: np.ndarray) -> None:
        """Update running average of face embeddings."""
        if self._mean_face_embed is None:
            self._mean_face_embed = embed.copy()
            self._face_count = 1
        else:
            n = self._face_count
            self._mean_face_embed = (self._mean_face_embed * n + embed) / (n + 1)
            self._face_count += 1


class SpeakerRegistry:
    """Thread-safe registry of all discovered speakers."""

    def __init__(self):
        self._profiles: dict[int, SpeakerProfile] = {}
        self._lock = threading.Lock()
        self._counter: int = 0

    def all_profiles(self) -> list[SpeakerProfile]:
        with self._lock:
            return list(self._profiles.values())

    def get(self, speaker_id: int) -> Optional[SpeakerProfile]:
        with self._lock:
            return self._profiles.get(speaker_id)

    def find_by_voice(self, voice_embed: np.ndarray, threshold: float) -> Optional[SpeakerProfile]:
        """Find best-matching profile by voice embedding cosine similarity."""
        best, best_score = None, threshold
        with self._lock:
            for p in self._profiles.values():
                me = p.mean_voice_embedding()
                if me is None:
                    continue
                score = cosine_similarity(voice_embed, me)
                if score > best_score:
                    best_score, best = score, p
        return best

    def find_by_face(self, face_embed: np.ndarray, threshold: float) -> Optional[SpeakerProfile]:
        """Find best-matching profile by face embedding cosine similarity."""
        best, best_score = None, threshold
        with self._lock:
            for p in self._profiles.values():
                me = p.mean_face_embedding()
                if me is None:
                    continue
                score = cosine_similarity(face_embed, me)
                if score > best_score:
                    best_score, best = score, p
        return best

    def create_new(
        self,
        timestamp: float,
        voice_embed: Optional[np.ndarray] = None,
        face_embed: Optional[np.ndarray] = None,
        face_id: Optional[int] = None,
    ) -> SpeakerProfile:
        """Create a new speaker profile and register it."""
        with self._lock:
            self._counter += 1
            sid = self._counter
            profile = SpeakerProfile(
                speaker_id=sid,
                speaker_name=f"Speaker_{sid}",
                first_seen=timestamp,
                last_seen=timestamp,
                face_ids={face_id} if face_id is not None else set(),
            )
            if voice_embed is not None:
                profile.update_voice_embedding(voice_embed)
            if face_embed is not None:
                profile.update_face_embedding(face_embed)
            self._profiles[sid] = profile
            logger.info(f"New speaker created: {profile.speaker_name}")
        return profile

    def update(
        self,
        profile: SpeakerProfile,
        timestamp: float,
        voice_embed: Optional[np.ndarray] = None,
        face_embed: Optional[np.ndarray] = None,
        face_id: Optional[int] = None,
        duration: float = 0.0,
        words: int = 0,
    ) -> None:
        """Update a profile's embeddings and statistics."""
        with self._lock:
            if voice_embed is not None:
                profile.update_voice_embedding(voice_embed)
            if face_embed is not None:
                profile.update_face_embedding(face_embed)
            if face_id is not None:
                profile.face_ids.add(face_id)
            profile.total_speaking_time += duration
            profile.word_count += words
            profile.last_seen = timestamp
