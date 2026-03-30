"""Speech-to-Text engine — wraps faster-whisper (local) or OpenAI (hybrid)."""

import logging
import os
import tempfile
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class STTBackend(Protocol):
    def transcribe(self, audio: np.ndarray, t_start: float) -> list[dict]:
        """Return list of {text, start, end} dicts with absolute timestamps."""
        ...


class LocalSTTBackend:
    """faster-whisper local transcription backend."""

    def __init__(self, config):
        from faster_whisper import WhisperModel

        from utils.gpu_utils import select_whisper_model

        model_name = select_whisper_model(config.local.whisper_model)
        compute_type = config.local.whisper_compute_type
        device = config.device

        logger.info(f"Loading faster-whisper model '{model_name}' on {device}...")
        self._model = WhisperModel(
            model_size_or_path=model_name,
            device=device,
            compute_type=compute_type,
        )
        logger.info("faster-whisper loaded.")

    def transcribe(self, audio: np.ndarray, t_start: float) -> list[dict]:
        segments, _ = self._model.transcribe(
            audio,
            beam_size=5,
            word_timestamps=True,
            language=None,  # auto-detect
        )
        results = []
        for seg in segments:
            results.append(
                {
                    "text": seg.text.strip(),
                    "start": t_start + seg.start,
                    "end": t_start + seg.end,
                }
            )
        return results


class HybridSTTBackend:
    """OpenAI Whisper API backend."""

    def __init__(self, config):
        import openai

        api_key = config.hybrid.openai_api_key or os.environ.get("OPENAI_API_KEY")
        self._client = openai.OpenAI(api_key=api_key)
        logger.info("OpenAI STT backend initialized.")

    def transcribe(self, audio: np.ndarray, t_start: float) -> list[dict]:
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        try:
            sf.write(tmp_path, audio, 16000)
            with open(tmp_path, "rb") as f:
                response = self._client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )
            results = []
            for seg in response.segments:
                results.append(
                    {
                        "text": seg.text.strip(),
                        "start": t_start + seg.start,
                        "end": t_start + seg.end,
                    }
                )
            return results
        finally:
            os.unlink(tmp_path)


class STTEngine:
    """Unified STT interface — selects backend based on config mode."""

    def __init__(self, config):
        if config.mode == "local":
            self._backend = LocalSTTBackend(config)
        else:
            self._backend = HybridSTTBackend(config)

    def transcribe(self, audio: np.ndarray, t_start: float) -> list[dict]:
        """Transcribe audio to word-timestamped segments.

        Returns:
            List of {"text": str, "start": float, "end": float}
        """
        try:
            return self._backend.transcribe(audio, t_start)
        except Exception as e:
            logger.error(f"STT error: {e}")
            return []
