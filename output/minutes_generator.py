"""Meeting minutes generation with pluggable backends (Ollama, Claude, OpenAI)."""

import logging
import os
import re
from typing import Protocol

logger = logging.getLogger(__name__)


class MinutesBackend(Protocol):
    """Interface for minutes generation backends."""
    def generate(self, transcript_md: str) -> str:
        """Generate meeting minutes from transcript markdown."""
        ...


class OllamaBackend:
    """Generate minutes using locally-hosted Ollama model."""

    def __init__(self, config):
        try:
            import requests
        except ImportError:
            raise ImportError("requests required for Ollama backend: pip install requests")
        self._requests = requests
        self._cfg = config.minutes.ollama
        self._url = self._cfg.get("url", "http://localhost:11434")
        self._model = self._cfg.get("model", "qwen:7b")
        self._max_tokens = self._cfg.get("max_tokens", 2000)
        self._temperature = self._cfg.get("temperature", 0.3)
        self._chunk_tokens = self._cfg.get("chunk_tokens", 3000)

    def generate(self, transcript_md: str) -> str:
        """Generate minutes, chunking transcript if too large."""
        chunks = self._chunk_transcript(transcript_md, self._chunk_tokens)
        if len(chunks) == 1:
            return self._generate_chunk(chunks[0])
        
        # Summarize each chunk, then merge
        summaries = [self._generate_chunk(chunk) for chunk in chunks]
        merged = "\n\n".join(summaries)
        return self._generate_chunk(merged)

    def _chunk_transcript(self, text: str, max_tokens: int) -> list[str]:
        """Split transcript into chunks of ~max_tokens words."""
        words = text.split()
        chunks = []
        current = []
        for word in words:
            current.append(word)
            if len(current) >= max_tokens:
                chunks.append(" ".join(current))
                current = []
        if current:
            chunks.append(" ".join(current))
        return chunks if chunks else [text]

    def _generate_chunk(self, chunk: str) -> str:
        """Generate minutes for a single chunk via Ollama API."""
        prompt = (
            "Produce concise meeting minutes in markdown:\n"
            "1) Summary (2-3 sentences)\n"
            "2) Participants\n"
            "3) Key Points\n"
            "4) Decisions\n"
            "5) Action Items\n\n"
            "Transcript:\n" + chunk + "\n\nMinutes:"
        )
        
        try:
            resp = self._requests.post(
                f"{self._url}/api/generate",
                json={
                    "model": self._model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": self._temperature,
                },
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip() or "(no response)"
        except Exception as exc:
            logger.error(f"Ollama generation failed: {exc}")
            raise


class ClaudeBackend:
    """Generate minutes using Claude API."""

    def __init__(self, config):
        import anthropic
        self._client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY")
        )
        self._model = config.minutes.claude.get("model", "claude-opus-4.5")

    def generate(self, transcript_md: str) -> str:
        prompt = (
            "You are an expert meeting secretary. Generate comprehensive meeting minutes "
            "in markdown format:\n"
            "1) Meeting Summary (2-3 sentences)\n"
            "2) Participants (with estimated speaking time)\n"
            "3) Key Discussion Points\n"
            "4) Decisions Made\n"
            "5) Action Items (with speaker attribution)\n"
            "6) Next Steps\n\n"
            "Transcript:\n" + transcript_md + "\n\nGenerate the minutes:"
        )
        
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text


class OpenAIBackend:
    """Generate minutes using OpenAI API."""

    def __init__(self, config):
        import openai
        self._client = openai.OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY")
        )
        self._model = config.minutes.openai.get("model", "gpt-4-turbo")

    def generate(self, transcript_md: str) -> str:
        prompt = (
            "You are an expert meeting secretary. Generate comprehensive meeting minutes "
            "in markdown format:\n"
            "1) Meeting Summary (2-3 sentences)\n"
            "2) Participants (with estimated speaking time)\n"
            "3) Key Discussion Points\n"
            "4) Decisions Made\n"
            "5) Action Items (with speaker attribution)\n"
            "6) Next Steps\n\n"
            "Transcript:\n" + transcript_md + "\n\nGenerate the minutes:"
        )
        
        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content


class MinutesGenerator:
    """Unified minutes generation interface — selects backend from config."""

    def __init__(self, config):
        self._store = None
        provider = config.minutes.get("provider", "ollama").lower()
        
        logger.info(f"Minutes provider: {provider}")
        
        if provider == "ollama":
            self._backend = OllamaBackend(config)
        elif provider == "claude":
            self._backend = ClaudeBackend(config)
        elif provider == "openai":
            self._backend = OpenAIBackend(config)
        else:
            raise ValueError(f"Unknown minutes provider: {provider}")

    def generate(self, store, registry) -> str:
        """Generate minutes from transcript store."""
        transcript_md = store.export_markdown_string(registry)
        if not transcript_md.strip():
            return "# Meeting Minutes\n\n_No transcript available._"
        
        logger.info("Generating meeting minutes...")
        return self._backend.generate(transcript_md)

    def save(self, minutes: str, path: str) -> None:
        """Save minutes to file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(minutes)
        logger.info(f"Minutes saved to {path}")
