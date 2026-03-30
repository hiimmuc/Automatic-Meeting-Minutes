"""Voice Activity Detection using silero-VAD.

Accumulates raw audio chunks into sliding windows and emits SpeechSegment
objects only for audio that contains speech.
"""

import logging

import numpy as np
import torch

from utils.sync import (
    AudioChunk,
    SpeechSegment,
    raw_audio_queue,
    shutdown_event,
    speech_segments_queue,
)

logger = logging.getLogger(__name__)


class VADProcessor:
    """Silero-VAD based voice activity detector with sliding window buffering."""

    def __init__(self, config):
        self.sample_rate: int = config.audio.sample_rate
        self.chunk_samples: int = int(config.audio.chunk_duration_s * self.sample_rate)
        self.overlap_samples: int = int(config.audio.overlap_duration_s * self.sample_rate)
        self.stride_samples: int = self.chunk_samples - self.overlap_samples
        self.threshold: float = config.audio.vad_threshold

        logger.info("Loading silero-VAD model...")
        self._model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            verbose=False,
        )
        (self._get_speech_timestamps, _, _, *_) = utils
        self._model.eval()
        logger.info("silero-VAD loaded.")

        self._buffer: np.ndarray = np.array([], dtype=np.float32)
        self._buffer_start_time: float = 0.0

    def _contains_speech(self, audio: np.ndarray) -> bool:
        """Return True if silero-VAD detects speech in the audio."""
        tensor = torch.from_numpy(audio)
        timestamps = self._get_speech_timestamps(
            tensor,
            self._model,
            sampling_rate=self.sample_rate,
            threshold=self.threshold,
        )
        return len(timestamps) > 0

    def run(self) -> None:
        """Process raw audio queue and emit speech segments."""
        logger.info("VAD processor started.")
        first_chunk = True

        while not shutdown_event.is_set():
            try:
                chunk: AudioChunk = raw_audio_queue.get(timeout=0.5)
            except Exception:
                continue

            if first_chunk:
                self._buffer_start_time = chunk.timestamp
                first_chunk = False

            self._buffer = np.concatenate([self._buffer, chunk.audio])

            while len(self._buffer) >= self.chunk_samples:
                window = self._buffer[: self.chunk_samples]
                t_start = self._buffer_start_time
                t_end = t_start + self.chunk_samples / self.sample_rate

                if self._contains_speech(window):
                    segment = SpeechSegment(
                        audio=window.copy(),
                        start_time=t_start,
                        end_time=t_end,
                    )
                    speech_segments_queue.put(segment)
                    logger.debug(f"Speech segment emitted: [{t_start:.2f}, {t_end:.2f}]")

                # Slide the buffer forward by stride_samples
                self._buffer = self._buffer[self.stride_samples :]
                self._buffer_start_time += self.stride_samples / self.sample_rate

        logger.info("VAD processor stopped.")
