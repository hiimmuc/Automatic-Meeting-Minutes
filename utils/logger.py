"""Colored console logger for the meeting minutes pipeline."""

import logging
import sys


class ColoredFormatter(logging.Formatter):
    """
    Formatter that applies ANSI color codes by log level:
      DEBUG    → cyan
      INFO     → green
      WARNING  → yellow
      ERROR    → red
      CRITICAL → bold red
    """

    _RESET = "\033[0m"
    _COLORS = {
        logging.DEBUG:    "\033[36m",   # cyan
        logging.INFO:     "\033[32m",   # green
        logging.WARNING:  "\033[33m",   # yellow
        logging.ERROR:    "\033[31m",   # red
        logging.CRITICAL: "\033[1;31m", # bold red
    }
    _FMT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
    _DATE_FMT = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        color = self._COLORS.get(record.levelno, self._RESET)
        formatter = logging.Formatter(
            fmt=f"{color}{self._FMT}{self._RESET}",
            datefmt=self._DATE_FMT,
        )
        return formatter.format(record)


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure the root logger with a colored console handler.
    Call once at application entry point (main.py or streamlit_app.py).
    All module-level loggers created with logging.getLogger(__name__)
    automatically inherit this configuration.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColoredFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # Silence noisy third-party loggers
    for noisy in ("urllib3", "httpx", "httpcore", "streamlit", "watchdog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
