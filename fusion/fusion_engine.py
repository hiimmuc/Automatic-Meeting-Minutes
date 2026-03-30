"""Fusion engine — merges audio and video evidence to assign speaker identities.

Reads AudioSegment objects and correlates them with video TrackedFrames
to produce TranscriptEntry objects with confident speaker labels.
"""

import logging
import time
from collections import deque
from typing import Optional

from fusion.speaker_profile import SpeakerProfile, SpeakerRegistry, cosine_similarity
from utils.sync import AudioSegment, FaceState, TrackedFrame, TranscriptEntry

logger = logging.getLogger(__name__)


class FusionEngine:
    """Core speaker attribution engine combining audio + video + lip-sync evidence."""

    def __init__(self, config, registry: SpeakerRegistry, transcript_store):
        self._cfg = config.fusion
        self._registry = registry
        self._store = transcript_store
        # Rolling video buffer — ~20s at 15fps
        self._video_buffer: deque[TrackedFrame] = deque(maxlen=300)
        self._audio_buffer: deque[AudioSegment] = deque(maxlen=100)
        self._last_new_speaker_time: float = 0.0

    def add_video_frame(self, tracked: TrackedFrame) -> None:
        self._video_buffer.append(tracked)

    def add_audio_segment(self, segment: AudioSegment) -> None:
        self._audio_buffer.append(segment)

    def tick(self) -> None:
        """Process all pending audio segments. Called by fusion loop thread."""
        while self._audio_buffer:
            segment = self._audio_buffer.popleft()
            entry = self._resolve_speaker(segment)
            if entry is not None:
                self._store.add(entry)

    # ─────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────

    def _video_frames_in_window(self, t_start: float, t_end: float) -> list[TrackedFrame]:
        return [f for f in self._video_buffer if t_start <= f.timestamp <= t_end]

    def _lip_score_and_face(
        self, t_start: float, t_end: float
    ) -> tuple[float, Optional[FaceState]]:
        """Compute lip-sync score and identify the most likely speaking face."""
        frames = self._video_frames_in_window(t_start, t_end)
        if not frames:
            return 0.0, None

        # Count frames each face is marked as speaking
        speaking_counts: dict[int, int] = {}
        face_by_id: dict[int, FaceState] = {}
        for frm in frames:
            for fs in frm.faces:
                if fs.is_speaking:
                    speaking_counts[fs.face_id] = speaking_counts.get(fs.face_id, 0) + 1
                face_by_id[fs.face_id] = fs  # keep latest state

        if not speaking_counts:
            return 0.0, None

        if len(speaking_counts) == 1:
            fid = next(iter(speaking_counts))
            return 1.0, face_by_id.get(fid)

        # Multiple faces speaking — pick the one with most speaking frames
        best_fid = max(speaking_counts, key=speaking_counts.__getitem__)
        return 0.5, face_by_id.get(best_fid)

    def _resolve_speaker(self, segment: AudioSegment) -> Optional[TranscriptEntry]:
        if not segment.text:
            return None

        voice_embed = segment.voice_embedding
        t_start, t_end = segment.start_time, segment.end_time
        duration = max(t_end - t_start, 0.0)
        words = len(segment.text.split())

        lip_score, speaking_face = self._lip_score_and_face(t_start, t_end)

        # ── 1. Try voice match ────────────────────────────────────────
        profile: Optional[SpeakerProfile] = None
        score_audio = 0.0
        if voice_embed is not None:
            profile = self._registry.find_by_voice(
                voice_embed, self._cfg.voice_similarity_threshold
            )
            if profile is not None:
                me = profile.mean_voice_embedding()
                score_audio = cosine_similarity(voice_embed, me) if me is not None else 0.0

        # ── 2. Try face match ─────────────────────────────────────────
        score_face = 0.0
        face_profile: Optional[SpeakerProfile] = None
        if speaking_face is not None and speaking_face.face_embedding is not None:
            face_profile = self._registry.find_by_face(
                speaking_face.face_embedding, self._cfg.face_similarity_threshold
            )
            if face_profile is not None:
                me = face_profile.mean_face_embedding()
                score_face = (
                    cosine_similarity(speaking_face.face_embedding, me) if me is not None else 0.0
                )

        # ── 3. Compute weighted confidence ────────────────────────────
        w = self._cfg
        confidence = (
            w.audio_weight * score_audio
            + w.lip_weight * lip_score
            + w.face_embed_weight * score_face
        )

        # ── 4. Assign speaker ─────────────────────────────────────────
        # Voice match above threshold is authoritative — confidence used only
        # for display quality, not as a gate for assignment.
        if profile is not None:
            face_embed = speaking_face.face_embedding if speaking_face else None
            face_id = speaking_face.face_id if speaking_face else None
            self._registry.update(
                profile,
                t_end,
                voice_embed=voice_embed,
                face_embed=face_embed,
                face_id=face_id,
                duration=duration,
                words=words,
            )
        elif face_profile is not None and score_face > self._cfg.face_similarity_threshold:
            # Face match only
            profile = face_profile
            self._registry.update(
                profile,
                t_end,
                voice_embed=voice_embed,
                duration=duration,
                words=words,
            )
        elif voice_embed is not None:
            # New speaker — respect cooldown
            now = time.monotonic()
            if now - self._last_new_speaker_time >= self._cfg.new_speaker_cooldown_s:
                face_embed = speaking_face.face_embedding if speaking_face else None
                face_id = speaking_face.face_id if speaking_face else None
                profile = self._registry.create_new(
                    t_end,
                    voice_embed=voice_embed,
                    face_embed=face_embed,
                    face_id=face_id,
                )
                self._last_new_speaker_time = now
            else:
                # Unknown during cooldown — skip or use last known
                return None
        else:
            return None  # no evidence at all

        return TranscriptEntry(
            speaker_id=profile.speaker_id,
            speaker_name=profile.speaker_name,
            text=segment.text,
            start_time=t_start,
            end_time=t_end,
            confidence=min(confidence, 1.0),
        )
