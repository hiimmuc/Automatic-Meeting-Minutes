"""Thread-safe, ordered transcript storage."""

import json
import threading
import logging
from datetime import timedelta
from typing import Optional

from utils.sync import TranscriptEntry

logger = logging.getLogger(__name__)


def _fmt_time(seconds: float) -> str:
    """Format seconds to HH:MM:SS."""
    return str(timedelta(seconds=int(seconds)))[:-3] if seconds >= 3600 \
        else f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


class TranscriptStore:
    """Thread-safe ordered store for TranscriptEntry objects."""

    def __init__(self):
        self._entries: list[TranscriptEntry] = []
        self._lock = threading.RLock()
        self._new_entry_event = threading.Event()

    def add(self, entry: TranscriptEntry) -> None:
        with self._lock:
            self._entries.append(entry)
        self._new_entry_event.set()
        logger.debug(f"Transcript: {entry.speaker_name}: {entry.text[:60]}")

    def get_all(self) -> list[TranscriptEntry]:
        with self._lock:
            return list(self._entries)

    def get_since(self, index: int) -> list[TranscriptEntry]:
        """Return entries from index onward (for incremental UI updates)."""
        with self._lock:
            return list(self._entries[index:])

    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def wait_for_new(self, timeout: float = 1.0) -> bool:
        """Block until a new entry arrives. Returns True if new entry."""
        triggered = self._new_entry_event.wait(timeout)
        self._new_entry_event.clear()
        return triggered

    def export_json(self, path: str) -> None:
        entries = self.get_all()
        data = [
            {
                "speaker_id": e.speaker_id,
                "speaker_name": e.speaker_name,
                "text": e.text,
                "start_time": round(e.start_time, 3),
                "end_time": round(e.end_time, 3),
                "confidence": round(e.confidence, 3),
            }
            for e in entries
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Transcript saved to {path} ({len(entries)} entries)")

    def export_markdown_string(self, registry=None) -> str:
        """Return transcript as a markdown-formatted string."""
        lines = []
        for e in self.get_all():
            time_str = _fmt_time(e.start_time)
            lines.append(f"**{e.speaker_name}** [{time_str}]")
            lines.append(e.text)
            lines.append("")
        return "\n".join(lines)

    def export_markdown(self, path: str, registry=None) -> None:
        content = self.export_markdown_string(registry)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Transcript markdown saved to {path}")
