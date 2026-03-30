"""Speaker diarization — identifies *who* spoke in each segment.

Provides voice embeddings used by the fusion engine for speaker re-identification.
Wraps pyannote.audio (local) or AssemblyAI (hybrid).
"""

import logging
import os
from typing import Protocol

import numpy as np
import torch

logger = logging.getLogger(__name__)


class DiarizationBackend(Protocol):
    def diarize(self, audio: np.ndarray, t_start: float) -> list[dict]:
        """
        Returns list of:
          {speaker_label, t_start, t_end, voice_embedding}
        """
        ...


class LocalDiarizationBackend:
    """pyannote.audio local diarization + voice embedding backend."""

    def __init__(self, config):
        from pyannote.audio import Inference, Model, Pipeline

        hf_token = config.local.hf_token or os.environ.get("HF_TOKEN")
        device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        logger.info("Loading pyannote diarization pipeline...")
        self._pipeline = Pipeline.from_pretrained(
            config.local.diarization_model,
            use_auth_token=hf_token,
        )
        self._pipeline = self._pipeline.to(device)

        logger.info("Loading pyannote speaker embedding model...")
        emb_model = Model.from_pretrained(
            "pyannote/embedding",
            use_auth_token=hf_token,
        )
        self._inference = Inference(emb_model, window="whole")
        self._inference = self._inference.to(device)
        self._sample_rate = config.audio.sample_rate
        logger.info("pyannote diarization loaded.")

    def diarize(self, audio: np.ndarray, t_start: float) -> list[dict]:
        waveform = torch.from_numpy(audio).unsqueeze(0)  # (1, N)
        input_dict = {"waveform": waveform, "sample_rate": self._sample_rate}

        diarization = self._pipeline(input_dict)
        results = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            seg_start = t_start + turn.start
            seg_end = t_start + turn.end
            start_sample = int(turn.start * self._sample_rate)
            end_sample = int(turn.end * self._sample_rate)
            seg_audio = audio[start_sample:end_sample]

            if len(seg_audio) < 160:  # skip too-short segments
                continue

            try:
                seg_waveform = torch.from_numpy(seg_audio).unsqueeze(0)
                embedding = self._inference(
                    {"waveform": seg_waveform, "sample_rate": self._sample_rate}
                )
                voice_embed = np.array(embedding).flatten()
            except Exception as e:
                logger.warning(f"Embedding extraction failed: {e}")
                voice_embed = None

            results.append(
                {
                    "speaker_label": speaker,
                    "t_start": seg_start,
                    "t_end": seg_end,
                    "voice_embedding": voice_embed,
                }
            )
        return results


class HybridDiarizationBackend:
    """AssemblyAI cloud diarization backend."""

    def __init__(self, config):
        import assemblyai as aai

        aai.settings.api_key = config.hybrid.assemblyai_api_key or os.environ.get(
            "ASSEMBLYAI_API_KEY"
        )
        self._sample_rate = config.audio.sample_rate
        logger.info("AssemblyAI diarization backend initialized.")

    def diarize(self, audio: np.ndarray, t_start: float) -> list[dict]:
        import tempfile

        import assemblyai as aai
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        try:
            sf.write(tmp_path, audio, self._sample_rate)
            config = aai.TranscriptionConfig(speaker_labels=True)
            transcriber = aai.Transcriber()
            transcript = transcriber.transcribe(tmp_path, config=config)

            results = []
            for utt in transcript.utterances or []:
                results.append(
                    {
                        "speaker_label": f"SPEAKER_{utt.speaker}",
                        "t_start": t_start + utt.start / 1000.0,
                        "t_end": t_start + utt.end / 1000.0,
                        "voice_embedding": None,
                    }
                )
            return results
        finally:
            os.unlink(tmp_path)


class DiarizationEngine:
    """Unified diarization interface — selects backend from config."""

    def __init__(self, config):
        if config.mode == "local":
            self._backend = LocalDiarizationBackend(config)
        else:
            self._backend = HybridDiarizationBackend(config)

    def diarize(self, audio: np.ndarray, t_start: float) -> list[dict]:
        """Run diarization on audio. Returns speaker segments with embeddings."""
        try:
            return self._backend.diarize(audio, t_start)
        except Exception as e:
            logger.error(f"Diarization error: {e}")
            return []
