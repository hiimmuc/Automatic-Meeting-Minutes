"""Live terminal UI using the rich library."""

import logging
from datetime import timedelta

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text

from output.transcript_store import TranscriptStore
from fusion.speaker_profile import SpeakerRegistry

logger = logging.getLogger(__name__)

_SPEAKER_COLORS = ["cyan", "green", "yellow", "magenta", "blue", "red"]


def _fmt_time(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    return str(td)[2:] if seconds < 3600 else str(td)


class TerminalDisplay:
    """Renders a live-updating table of transcript entries in the terminal."""

    def __init__(
        self,
        store: TranscriptStore,
        registry: SpeakerRegistry,
        refresh_per_second: int = 4,
        max_rows: int = 20,
    ):
        self._store = store
        self._registry = registry
        self._refresh = refresh_per_second
        self._max_rows = max_rows
        self._console = Console()

    def _speaker_color(self, speaker_id: int) -> str:
        return _SPEAKER_COLORS[speaker_id % len(_SPEAKER_COLORS)]

    def _build_table(self) -> Table:
        entries = self._store.get_all()[-self._max_rows:]
        table = Table(
            title="🎙️  Meeting Transcript",
            show_header=True,
            header_style="bold white",
            expand=True,
        )
        table.add_column("Time", style="dim", width=8)
        table.add_column("Speaker", width=14)
        table.add_column("Text")
        table.add_column("Conf", width=6, justify="right")

        for e in entries:
            color = self._speaker_color(e.speaker_id)
            conf_str = f"{e.confidence:.0%}"
            if e.confidence < 0.5:
                conf_str = f"[dim]{conf_str}[/dim]"
            table.add_row(
                _fmt_time(e.start_time),
                Text(e.speaker_name, style=f"bold {color}"),
                e.text,
                conf_str,
            )
        return table

    def _build_stats(self) -> str:
        profiles = self._registry.all_profiles()
        if not profiles:
            return ""
        total = sum(p.total_speaking_time for p in profiles) or 1.0
        parts = []
        for p in profiles:
            color = self._speaker_color(p.speaker_id)
            pct = p.total_speaking_time / total * 100
            parts.append(f"[{color}]{p.speaker_name}[/{color}]: {pct:.0f}%")
        return "  |  ".join(parts)

    def run(self) -> None:
        """Block-run the live terminal display until shutdown."""
        from utils.sync import shutdown_event

        with Live(
            self._build_table(),
            console=self._console,
            refresh_per_second=self._refresh,
            screen=False,
        ) as live:
            while not shutdown_event.is_set():
                self._store.wait_for_new(timeout=0.5)
                live.update(self._build_table())
                stats = self._build_stats()
                if stats:
                    self._console.print(stats, end="\r")
