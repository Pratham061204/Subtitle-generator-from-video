
import os
import uuid
import traceback
import tempfile
import subprocess
import shutil
from pathlib import Path

import gradio as gr
from faster_whisper import WhisperModel
from pydub import AudioSegment
import pysrt

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL      = "small"          # tiny / base / small / medium
MAX_UPLOAD_MB      = 200              # reject files larger than this on arrival
MAX_DURATION_SEC   = 1800             # 30 minutes
MAX_WORDS_PER_LINE = 7
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# ── Global model cache ─────────────────────────────────────────────────────────
_MODEL: WhisperModel = None
_MODEL_SIZE: str = None


# ── Model loader ───────────────────────────────────────────────────────────────
def ensure_model(model_size: str = DEFAULT_MODEL) -> WhisperModel:
    """Load (or reuse) a faster-whisper model on CPU with int8 quantization."""
    global _MODEL, _MODEL_SIZE
    if _MODEL is None or _MODEL_SIZE != model_size:
        print(f"[subtitle] Loading Whisper '{model_size}' — cpu/int8")
        _MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
        _MODEL_SIZE = model_size
    return _MODEL


# ── Upload validation ──────────────────────────────────────────────────────────
def validate_upload(file_path: str) -> None:
    """Raise ValueError with a user-friendly message if the upload is invalid."""
    ext = Path(file_path).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    size_mb = Path(file_path).stat().st_size / (1024 ** 2)
    if size_mb > MAX_UPLOAD_MB:
        raise ValueError(
            f"File is {size_mb:.0f} MB — limit is {MAX_UPLOAD_MB} MB."
        )


# ── FFprobe helpers ────────────────────────────────────────────────────────────
def probe_has_audio(video_path: str) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return b"audio" in result.stdout


def probe_duration(video_path: str) -> float:
    """Return video duration in seconds (0.0 if unknown)."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        return float(result.stdout.strip())
    except (ValueError, TypeError):
        return 0.0


# ── Audio extraction ───────────────────────────────────────────────────────────
def extract_audio(video_path: str, wav_path: str, sr: int = 16000) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-ac", "1", "-ar", str(sr), "-vn", str(wav_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"Audio extraction failed:\n{result.stderr.decode()}")


# ── VAD-based chunking (silero-vad, with fixed-window fallback) ────────────────
def _vad_timestamps(wav_path: str):
    """
    Return list of (start_sec, end_sec) speech regions via silero-vad.
    Falls back to 60-second fixed windows if silero-vad is not installed.
    """
    try:
        from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
        vad_model = load_silero_vad()
        wav = read_audio(wav_path, sampling_rate=16000)
        ts = get_speech_timestamps(
            wav, vad_model,
            sampling_rate=16000,
            min_silence_duration_ms=400,
            return_seconds=True,
        )
        return [(t["start"], t["end"]) for t in ts]
    except Exception:
        audio = AudioSegment.from_wav(wav_path)
        dur = len(audio) / 1000.0
        step = 60.0
        return [
            (i * step, min(i * step + step, dur))
            for i in range(int(dur // step) + 1)
            if i * step < dur
        ]


def split_audio_vad(wav_path: str, out_dir: str):
    """
    Split WAV at speech boundaries detected by silero-vad.
    Returns list of (chunk_wav_path, offset_sec) pairs.
    """
    os.makedirs(out_dir, exist_ok=True)
    audio = AudioSegment.from_wav(wav_path)
    pairs = []
    for i, (start_sec, end_sec) in enumerate(_vad_timestamps(wav_path)):
        chunk = audio[int(start_sec * 1000): int(end_sec * 1000)]
        path = os.path.join(out_dir, f"chunk_{i:04d}.wav")
        chunk.export(path, format="wav")
        pairs.append((path, start_sec))
    return pairs


# ── Transcription with native word timestamps ──────────────────────────────────
def transcribe_chunks(chunk_pairs, model: WhisperModel, task: str = "transcribe",
                      progress=gr.Progress()):
    """
    Transcribe VAD chunks and return (word_segments, detected_language).
    Uses faster-whisper's word_timestamps=True for precise per-word timing.
    """
    word_segs = []
    detected_lang = None
    total = len(chunk_pairs)

    progress(0, desc="Starting transcription…")
    for idx, (chunk_path, offset_sec) in enumerate(chunk_pairs):
        progress(idx / total, desc=f"Transcribing segment {idx + 1}/{total}…")

        segments, info = model.transcribe(
            chunk_path,
            beam_size=5,
            task=task,
            word_timestamps=True,   # native per-word timing from Whisper
        )
        if detected_lang is None:
            detected_lang = info.language

        for seg in segments:
            if seg.words:
                # Use Whisper's actual per-word start/end (not linear interpolation)
                for w in seg.words:
                    word_segs.append({
                        "start": w.start + offset_sec,
                        "end":   w.end   + offset_sec,
                        "text":  w.word.strip(),
                    })
            else:
                # Segment without word-level data — keep as-is
                word_segs.append({
                    "start": seg.start + offset_sec,
                    "end":   seg.end   + offset_sec,
                    "text":  seg.text.strip(),
                })

    progress(1.0, desc="Transcription complete")
    return word_segs, detected_lang or "unknown"


# ── Group words into subtitle lines ───────────────────────────────────────────
def group_into_lines(word_segs, max_words: int = MAX_WORDS_PER_LINE):
    """Group individual word entries into subtitle lines of at most max_words."""
    lines = []
    i = 0
    while i < len(word_segs):
        batch = word_segs[i: i + max_words]
        lines.append({
            "start": batch[0]["start"],
            "end":   batch[-1]["end"],
            "text":  " ".join(w["text"] for w in batch),
        })
        i += max_words
    return lines


# ── SRT writer ─────────────────────────────────────────────────────────────────
def _to_subrip(t: float) -> pysrt.SubRipTime:
    h  = int(t // 3600)
    m  = int((t % 3600) // 60)
    s  = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    return pysrt.SubRipTime(h, m, s, ms)


def write_srt(segments, srt_path: str) -> str:
    subs = pysrt.SubRipFile()
    for idx, seg in enumerate(segments, start=1):
        subs.append(pysrt.SubRipItem(
            idx,
            start=_to_subrip(seg["start"]),
            end=_to_subrip(seg["end"]),
            text=seg["text"],
        ))
    subs.save(srt_path, encoding="utf-8")
    return srt_path


# ── Subtitle burning ───────────────────────────────────────────────────────────
def burn_subtitles(input_video: str, srt_path: str, output_video: str) -> None:
    # All three paths are UUID-named temporaries — no user input reaches FFmpeg
    cmd = [
        "ffmpeg", "-y",
        "-i", input_video,
        "-vf", f"subtitles={srt_path}",
        "-c:v", "libx264", "-crf", "23", "-preset", "fast",
        "-c:a", "copy",
        output_video,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"Subtitle burn failed:\n{result.stderr.decode()}")


# ── Main pipeline ──────────────────────────────────────────────────────────────
def subtitle_pipeline(
    video_file,
    model_choice: str = DEFAULT_MODEL,
    translate: bool = False,
    burn_subs: bool = True,
    progress=gr.Progress(),
):
    try:
        if video_file is None:
            return None, None, "No file uploaded."

        progress(0, desc="Validating upload…")

        # ── Validate file type and size ──────────────────────────────────
        src_path = getattr(video_file, "name", str(video_file))
        try:
            validate_upload(src_path)
        except ValueError as exc:
            return None, None, str(exc)

        # ── Load model (CPU/int8; fallback to tiny) ──────────────────────
        try:
            model = ensure_model(model_choice)
        except Exception as e1:
            progress(0.05, desc="Model failed — falling back to tiny…")
            try:
                model = ensure_model("tiny")
                model_choice = "tiny (fallback)"
            except Exception as e2:
                return None, None, f"Model load failed:\n{e1}\n\nFallback: {e2}"

        progress(0.08, desc=f"Model '{model_choice}' ready (cpu · int8)")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # ── Copy upload to a UUID-named path (no user string in FFmpeg) ──
            safe_id    = uuid.uuid4().hex
            suffix     = Path(src_path).suffix.lower()
            video_path = tmp / f"{safe_id}{suffix}"
            shutil.copyfile(src_path, video_path)
            progress(0.12, desc="File accepted")

            # ── Duration limit ────────────────────────────────────────────
            dur = probe_duration(str(video_path))
            if dur > MAX_DURATION_SEC:
                return None, None, (
                    f"Video is {dur / 60:.1f} min — "
                    f"limit is {MAX_DURATION_SEC // 60} min."
                )

            # ── Audio stream check ────────────────────────────────────────
            if not probe_has_audio(str(video_path)):
                return None, None, "No audio stream found in the uploaded file."

            # ── Extract mono 16 kHz WAV ───────────────────────────────────
            wav_path = tmp / f"{safe_id}.wav"
            extract_audio(str(video_path), str(wav_path))
            progress(0.22, desc="Audio extracted")

            # ── VAD-based segmentation ────────────────────────────────────
            chunks_dir  = tmp / "chunks"
            chunk_pairs = split_audio_vad(str(wav_path), str(chunks_dir))
            if not chunk_pairs:
                return None, None, "No speech detected after VAD segmentation."
            progress(0.30, desc=f"{len(chunk_pairs)} speech segments found")

            # ── Transcribe with word-level timestamps ─────────────────────
            task = "translate" if translate else "transcribe"
            word_segs, lang = transcribe_chunks(
                chunk_pairs, model, task=task, progress=progress
            )
            progress(0.82, desc=f"Language detected: {lang.upper()}")

            if not word_segs:
                return None, None, "No speech detected during transcription."

            # ── Group words → subtitle lines ──────────────────────────────
            subtitle_segs = group_into_lines(word_segs)

            # ── Write SRT to temp dir ─────────────────────────────────────
            srt_tmp = tmp / f"{safe_id}.srt"
            write_srt(subtitle_segs, str(srt_tmp))
            progress(0.87, desc="SRT written")

            # ── Persist outputs to /tmp (survives TemporaryDirectory GC) ──
            out_dir = Path(tempfile.gettempdir())
            srt_out = out_dir / f"{safe_id}.srt"
            shutil.copyfile(srt_tmp, srt_out)

            # ── Optional burn-in ──────────────────────────────────────────
            mp4_out = None
            if burn_subs:
                progress(0.90, desc="Burning subtitles into video…")
                mp4_out = out_dir / f"{safe_id}_subbed.mp4"
                try:
                    burn_subtitles(str(video_path), str(srt_tmp), str(mp4_out))
                except Exception as exc:
                    return (
                        str(srt_out), None,
                        f"SRT ready — burn-in failed:\n{exc}"
                    )

            progress(1.0, desc="Done!")
            status_lines = [
                f"Model    : {model_choice} (cpu · int8)",
                f"Language : {lang.upper()}",
                f"Segments : {len(subtitle_segs)}",
                f"SRT      : {srt_out.name}",
            ]
            if mp4_out:
                status_lines.append(f"MP4      : {mp4_out.name}")
            return (
                str(srt_out),
                str(mp4_out) if mp4_out else None,
                "\n".join(status_lines),
            )

    except Exception as exc:
        return None, None, f"ERROR:\n{exc}\n\nTraceback:\n{traceback.format_exc()}"


# ── Gradio UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(title="Subtitle Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Video → SRT Subtitle Generator\n"
        "Powered by **faster-whisper** (CTranslate2 · CPU · int8).  \n"
        "Accepts MP4, MOV, AVI, MKV, WebM — up to **200 MB / 30 min**."
    )

    video_in = gr.File(
        label="Upload Video",
        file_count="single",
        file_types=[".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"],
    )

    with gr.Row():
        model_dd = gr.Dropdown(
            choices=["tiny", "base", "small", "medium"],
            value=DEFAULT_MODEL,
            label="Whisper Model  (tiny = fastest · medium = most accurate)",
        )
        trans_cb = gr.Checkbox(label="Translate to English", value=False)
        burn_cb  = gr.Checkbox(label="Burn subtitles into MP4", value=True)

    btn = gr.Button("Generate Subtitles", variant="primary")

    with gr.Row():
        srt_out = gr.File(label="Download SRT")
        vid_out = gr.File(label="Download MP4 (with subs)")

    status_box = gr.Textbox(label="Status / Log", lines=8, interactive=False)

    btn.click(
        fn=subtitle_pipeline,
        inputs=[video_in, model_dd, trans_cb, burn_cb],
        outputs=[srt_out, vid_out, status_box],
        show_progress=True,
    )

demo.launch()
