# Automatic Meeting Minutes Recorder

Records a meeting from one microphone and one webcam, identifies who is speaking,
produces a live transcript, and generates structured meeting minutes at the end.

The system combines speaker diarization (audio), face tracking (video), and
lip-sync detection (video) in a fused pipeline. It runs fully locally on an
NVIDIA GPU or in hybrid mode with cloud speech APIs.

---

## Table of Contents

- [Automatic Meeting Minutes Recorder](#automatic-meeting-minutes-recorder)
  - [Table of Contents](#table-of-contents)
  - [Requirements](#requirements)
  - [Setup](#setup)
  - [Running](#running)
  - [Web UI](#web-ui)
  - [Stopping and Exporting](#stopping-and-exporting)
  - [Project Structure](#project-structure)
  - [Configuration](#configuration)
  - [VRAM Usage](#vram-usage)
  - [Running Tests](#running-tests)
  - [Deployment Modes](#deployment-modes)
    - [Local Mode](#local-mode)
    - [Hybrid Mode](#hybrid-mode)
  - [Logging](#logging)
  - [Architecture Overview](#architecture-overview)
  - [Troubleshooting](#troubleshooting)
  - [License](#license)

---

## Requirements

- NVIDIA GPU with at least 4 GB VRAM and CUDA 11.8+
- Python 3.10
- Conda (recommended) or pip
- Hugging Face account with pyannote/speaker-diarization-3.1 access accepted at
  <https://huggingface.co/pyannote/speaker-diarization-3.1>

---

## Setup

Create and activate the conda environment:

```bash
conda env create -f environment.yaml
conda activate auto_mom
```

Accept the pyannote license on Hugging Face, then set your token:

```bash
export HF_TOKEN=hf_your_token_here
```

For cloud meeting minutes generation via Claude (optional):

```bash
export ANTHROPIC_API_KEY=sk-ant-your_key_here
```

Edit `config.yaml` to adjust microphone index, camera index, model sizes,
and deployment mode (local or hybrid).

---

## Running

Start the terminal + Streamlit UI together:

```bash
python main.py
```

Start only the Streamlit web interface (launches the full pipeline internally):

```bash
streamlit run ui/streamlit_app.py
```

The Streamlit UI is available at `http://localhost:8501` by default.

---

## Web UI

The live interface shows:

- **Webcam feed** with colored bounding boxes around tracked faces:
    - `Green box` — the person is currently speaking
    - `Red box` — the person is tracked but silent
    - Label shows the DeepSORT track ID and speaking status

- **Live transcript** with color-coded speaker names and timestamps

- **Speaker statistics** showing talk-time percentage per speaker

- **Export buttons** for the raw transcript and generated meeting minutes

---

## Stopping and Exporting

Press `Ctrl+C` in the terminal, or click "Stop Recording" in the web UI.

On exit the system saves:

```
transcript.json   — machine-readable transcript with timestamps
transcript.md     — human-readable formatted transcript
```

It then asks whether to generate meeting minutes via Claude.
Minutes are saved to `meeting_minutes.md`.

---

## Project Structure

```text
auto_mom/
├── main.py                          entry point and pipeline orchestrator
├── config.yaml                      all tunable parameters
├── environment.yaml                 conda environment definition
├── requirements.txt                 pip alternative
├── README.md                        this file
│
├── capture/
│   ├── __init__.py
│   ├── audio_capture.py             microphone stream (sounddevice)
│   └── video_capture.py             webcam stream (OpenCV)
│
├── audio/
│   ├── __init__.py
│   ├── vad.py                       voice activity detection (silero-VAD)
│   ├── stt.py                       speech to text (faster-whisper or OpenAI)
│   └── diarization.py               speaker diarization (pyannote or AssemblyAI)
│
├── vision/
│   ├── __init__.py
│   ├── face_tracker.py              face detection + tracking (InsightFace + DeepSORT)
│   └── lip_detector.py              mouth open/close detection (MediaPipe, MAR score)
│
├── fusion/
│   ├── __init__.py
│   ├── speaker_profile.py           per-speaker identity registry with running embeddings
│   └── fusion_engine.py             weighted audio + lip + face evidence fusion
│
├── output/
│   ├── __init__.py
│   ├── transcript_store.py          thread-safe ordered transcript storage
│   ├── terminal_display.py          rich live terminal table
│   └── minutes_generator.py         Claude API meeting minutes generation
│
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py             web interface with live video and transcript
│
├── utils/
│   ├── __init__.py
│   ├── gpu_utils.py                 VRAM detection and model auto-sizing
│   ├── logger.py                    colored console logger (green/yellow/red by level)
│   └── sync.py                      shared data structures, queues, events
│
└── tests/
    ├── __init__.py
    ├── test_fusion.py
    ├── test_lip_detector.py
    ├── test_speaker_profile.py
    ├── test_transcript_store.py
    └── test_vad.py
```

---

## Configuration

Key parameters in `config.yaml`:

| Parameter | Values | Default |
|-----------|--------|---------|
| `mode` | `local` or `hybrid` | `local` |
| `device` | `cuda` or `cpu` | `cuda` |
| `local.whisper_model` | `tiny` / `base` / `small` / `medium` / `large-v3` | `large-v3` |
| `local.hf_token` | Your HF token (or use `HF_TOKEN` env var) | `""` |
| `audio.chunk_duration_s` | STT window size in seconds | `3.0` |
| `fusion.voice_similarity_threshold` | cosine threshold for speaker re-id | `0.85` |
| `output.streamlit_port` | web UI port | `8501` |

---

## VRAM Usage

Local mode VRAM requirements:

| Model | VRAM |
|-------|------|
| faster-whisper large-v3 | ~3.0 GB |
| pyannote.audio 3.1 | ~0.5 GB |
| InsightFace buffalo_l | ~0.5 GB |
| silero-VAD | ~0.1 GB |
| **Total** | **~4.1 GB** |

- **6 GB GPU**: use `large-v3` (recommended)
- **4 GB GPU**: system auto-downgrades to `medium` (~2.6 GB)
- **MediaPipe** runs on CPU to preserve GPU VRAM

---

## Running Tests

```bash
python -m pytest tests/ -v
```

Expected output: 19 tests pass, 2 skipped (torch-dependent tests without torch installed).

---

## Deployment Modes

### Local Mode

Everything runs on-device. No internet required after first model download.

```yaml
mode: "local"
local:
  whisper_model: "large-v3"
  diarization_model: "pyannote/speaker-diarization-3.1"
```

### Hybrid Mode

STT and diarization use cloud APIs. Video processing stays local.

```yaml
mode: "hybrid"
hybrid:
  stt_provider: "openai"
  diarization_provider: "assemblyai"
  summary_provider: "anthropic"
  video_always_local: true
```

---

## Logging

All log output uses colored levels:

```text
GREEN    INFO       — normal operation
YELLOW   WARNING    — potential issues
RED      ERROR      — errors
BOLD RED CRITICAL   — critical errors
CYAN     DEBUG      — detailed debug info
```

Log messages include timestamp, level, module name, and message:

```text
02:33:01 [INFO    ] fusion.speaker_profile: New speaker created: Speaker_1
02:33:01 [WARNING ] audio.vad: Could not detect speech
02:33:01 [ERROR   ] main: Audio processing error: CUDA out of memory
```

To enable DEBUG logging (set in environment or code):

```bash
LOG_LEVEL=DEBUG python main.py
```

---

## Architecture Overview

```text
Mic -> AudioCapture -> VAD -> STT + Diarize -> FusionEngine ─┐
                                                                |-> TranscriptStore -> Terminal UI
Camera -> VideoCapture -> FaceTracker -> LipDetector ────────┘
                                              └─-> Streamlit Web UI
                                                  └─-> JSON Export
                                                  └─-> Claude Minutes
```

The system uses 10+ daemon threads:

- **Capture threads**: read from mic/camera (continuous)
- **Processing threads**: VAD, STT, diarization, face tracking, lip detection
- **Fusion thread**: merge audio/video evidence every 100ms
- **Output threads**: export transcript, update displays

All threads communicate via thread-safe queues.

---

## Troubleshooting

**CUDA out of memory**

Reduce model size in `config.yaml`:

```yaml
local:
  whisper_model: "medium"  # or "small"
```

**Microphone not detected**

List available audio devices:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Then set the index in `config.yaml`:

```yaml
mic_device_index: 2
```

**Camera not detected**

List available cameras:

```bash
python -c "import cv2; [print(i, cv2.VideoCapture(i).isOpened()) for i in range(5)]"
```

Then set the index in `config.yaml`:

```yaml
camera_index: 1
```

**pyannote license not accepted**

Visit <https://huggingface.co/pyannote/speaker-diarization-3.1> and accept the license.
Then set your HF token:

```bash
export HF_TOKEN=hf_your_token_here
```

---

## License

This project is provided as-is. See the instruction.md file for implementation details.

## Meeting Minutes Generation

The system supports three pluggable backends for generating meeting minutes:

### Ollama (Local, Recommended)

Requires locally-hosted Ollama with a Qwen model:

```bash
# Install and run Ollama
curl -fsSL https://ollama.ai/install.sh | sh
ollama run qwen:7b

# In config.yaml:
minutes:
  provider: "ollama"
  ollama:
    url: "http://localhost:11434"
    model: "qwen:7b"          # or qwen:14b for better quality
    max_tokens: 2000
    chunk_tokens: 3000        # auto-chunks large transcripts
```

Benefits: offline, private, no API cost, fast on local GPU.
Tradeoff: requires Ollama running and ~7-14 GB VRAM for model.

### Claude (Cloud)

Requires Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...

# In config.yaml:
minutes:
  provider: "claude"
  claude:
    model: "claude-opus-4.5"
```

### OpenAI (Cloud)

Requires OpenAI API key:

```bash
export OPENAI_API_KEY=sk-...

# In config.yaml:
minutes:
  provider: "openai"
  openai:
    model: "gpt-4-turbo"
```

---
