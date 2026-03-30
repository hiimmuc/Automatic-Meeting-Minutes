"""Microphone audio capture — feeds raw AudioChunk objects into raw_audio_queue."""

import logging
import time

import numpy as np
import sounddevice as sd

from utils.sync import AudioChunk, raw_audio_queue, shutdown_event

logger = logging.getLogger(__name__)


class AudioCapture:
    """Streams microphone audio into the shared queue using sounddevice."""

    def __init__(self, config):
        self.sample_rate: int = config.audio.sample_rate
        self.channels: int = config.audio.channels
        self.device_index = config.mic_device_index
        # Block size: 100ms worth of samples
        self.block_size: int = int(self.sample_rate * 0.1)

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning(f"Audio stream status: {status}")
        chunk = AudioChunk(
            audio=indata[:, 0].copy(),  # mono
            timestamp=time.monotonic(),
        )
        if not raw_audio_queue.full():
            raw_audio_queue.put_nowait(chunk)
        else:
            logger.debug("raw_audio_queue full — dropping chunk")

    def run(self) -> None:
        """Run audio capture loop. Blocks until shutdown_event is set."""
        logger.info(
            f"Starting audio capture (device={self.device_index}, rate={self.sample_rate})"
        )
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            device=self.device_index,
            blocksize=self.block_size,
            callback=self._callback,
        ):
            shutdown_event.wait()
        logger.info("Audio capture stopped.")
