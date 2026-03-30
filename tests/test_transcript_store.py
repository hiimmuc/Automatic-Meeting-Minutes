"""Tests for TranscriptStore thread safety and export."""

import threading
import json
import tempfile
import os

from utils.sync import TranscriptEntry
from output.transcript_store import TranscriptStore


def make_entry(i: int) -> TranscriptEntry:
    return TranscriptEntry(
        speaker_id=i % 3,
        speaker_name=f"Speaker_{i % 3}",
        text=f"Utterance number {i}",
        start_time=float(i),
        end_time=float(i) + 0.5,
        confidence=0.9,
    )


def test_add_and_count():
    store = TranscriptStore()
    for i in range(5):
        store.add(make_entry(i))
    assert store.count() == 5


def test_get_since():
    store = TranscriptStore()
    for i in range(10):
        store.add(make_entry(i))
    recent = store.get_since(7)
    assert len(recent) == 3
    assert recent[0].text == "Utterance number 7"


def test_concurrent_writes():
    store = TranscriptStore()
    n_threads, n_entries = 10, 50

    def writer():
        for i in range(n_entries):
            store.add(make_entry(i))

    threads = [threading.Thread(target=writer) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert store.count() == n_threads * n_entries


def test_export_json_roundtrip():
    store = TranscriptStore()
    for i in range(3):
        store.add(make_entry(i))

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        store.export_json(path)
        with open(path) as f:
            data = json.load(f)
        assert len(data) == 3
        assert data[0]["speaker_name"] == "Speaker_0"
        assert "text" in data[0]
    finally:
        os.unlink(path)


def test_wait_for_new_notified():
    store = TranscriptStore()

    def add_later():
        import time
        time.sleep(0.1)
        store.add(make_entry(0))

    t = threading.Thread(target=add_later)
    t.start()
    triggered = store.wait_for_new(timeout=1.0)
    t.join()
    assert triggered
