---
title: Llmsubtitlegen
emoji: 📚
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference


# Video Subtitle Generator

Automatic subtitle generation from video files using **faster-whisper** (CTranslate2 int8).  
Produces a downloadable `.srt` file and optionally burns subtitles directly into an `.mp4`.

**Live demo:** [(https://huggingface.co/spaces/Pratham06/llmsubtitlegen)](#) *(replace with your Space URL)*

---

## Features

- Transcribes speech using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — the CTranslate2-optimised Whisper runtime, significantly faster than OpenAI's original implementation
- **Native word-level timestamps** via `word_timestamps=True` — no linear interpolation; every word gets its actual start/end time from Whisper
- **VAD-based audio segmentation** using [silero-vad](https://github.com/snakers4/silero-vad) — splits audio at real speech boundaries instead of fixed 60-second windows, reducing transcription errors at chunk edges
- **Translate to English** — pass any non-English video and get an English SRT in one click (Whisper's built-in translate task)
- **Burn subtitles into MP4** — hardcodes the SRT into the output video via FFmpeg
- Detected language shown in the status log — you always know what language Whisper found
- Global model cache — model loads once per session, not once per request
- Upload limits enforced before processing: 200 MB file size, 30-minute duration, extension whitelist

---

## Supported Formats

| Format | Extension |
|--------|-----------|
| MPEG-4 | `.mp4` |
| QuickTime | `.mov` |
| AVI | `.avi` |
| Matroska | `.mkv` |
| WebM | `.webm` |
| MPEG-4 Audio | `.m4v` |

---

## Whisper Model Sizes

| Model | Speed | Accuracy | VRAM / RAM |
|-------|-------|----------|------------|
| `tiny` | Fastest | Lowest | ~390 MB |
| `base` | Fast | Low | ~740 MB |
| `small` | Moderate | Good | ~1.5 GB |
| `medium` | Slow | Best | ~3 GB |

Default is `small` — a good balance for free CPU inference.

---

## Local Setup

### Prerequisites

- Python 3.9+
- FFmpeg installed and on `PATH`

```bash
# Ubuntu / Debian
sudo apt-get install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows (winget)
winget install ffmpeg
```

### Install

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

### Run

```bash
python app.py
```

Open the Gradio UI at `http://127.0.0.1:7860`.

---

## Hugging Face Spaces Deployment

This app is designed for **free CPU Spaces**.

1. Create a new Space (SDK: **Gradio**).
2. Upload these three files:

| File | Purpose |
|------|---------|
| `app.py` | Main application (rename `subtitle.py` → `app.py`) |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System packages (`ffmpeg`) |

3. The Space installs `ffmpeg` via `packages.txt` and Python deps via `requirements.txt` automatically on build.

---

## File Structure

```
.
├── app.py               # Main Gradio app
├── requirements.txt     # Python dependencies
├── packages.txt         # System apt packages (ffmpeg)
└── README.md
```

---

## Dependencies

**Python (`requirements.txt`)**

```
faster-whisper
gradio
pydub
pysrt
silero-vad
```

**System (`packages.txt`)**

```
ffmpeg
```

---

## Pipeline Overview

```
Upload video
    │
    ▼
Validate (extension · size · duration)
    │
    ▼
Extract mono 16 kHz WAV  (ffmpeg)
    │
    ▼
VAD segmentation          (silero-vad → speech boundaries)
    │
    ▼
Transcribe each segment   (faster-whisper · word_timestamps=True)
    │
    ▼
Group words → subtitle lines  (≤7 words per line)
    │
    ▼
Write SRT                 (pysrt)
    │
    ├── Download SRT
    │
    └── [optional] Burn into MP4  (ffmpeg · libx264)
```

---

## Security Notes

- All FFmpeg calls use UUID-named temporary paths — no user-supplied filename ever reaches the shell
- File extension whitelist blocks non-video uploads
- File size (200 MB) and duration (30 min) limits prevent resource exhaustion on free CPU tiers

