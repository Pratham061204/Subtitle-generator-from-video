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

**Live demo:** [Open the Hugging Face Space](https://huggingface.co/spaces/Pratham06/llmsubtitlegen)

---

## Features

- Transcribes speech using [faster-whisper](https://github.com/SYSTRAN/faster-whisper), the CTranslate2-optimised Whisper runtime, significantly faster than OpenAI’s original implementation
- **Native word-level timestamps** via `word_timestamps=True` — every word gets its actual start/end time directly from Whisper
- **VAD-based audio segmentation** using [silero-vad](https://github.com/snakers4/silero-vad) — splits audio at real speech boundaries instead of fixed windows, reducing edge errors
- **Translate to English** — upload a non-English video and generate an English SRT in one click using Whisper’s built-in translation task
- **Burn subtitles into MP4** — hardcodes subtitles into the output video via FFmpeg
- Displays detected language in the status log
- Global model cache so the model loads once per session instead of once per request
- Enforces upload limits before processing: 200 MB max file size, 30-minute max duration, and extension whitelist

---
