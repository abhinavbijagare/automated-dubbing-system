#!/usr/bin/env python3
"""
Automated Video Dubbing: YouTube URL (any language) -> English-dubbed MP4.

Pipeline
    1. download   yt-dlp          -> source video (mp4)
    2. extract    ffmpeg          -> 16 kHz mono wav for ASR
    3. transcribe faster-whisper  -> timestamped English segments (Whisper "translate" task)
                                     (optional --polish: transcribe + Claude translation)
    4. voice      numpy           -> pick male/female English voice from the speaker's pitch
    5. synthesize edge-tts        -> one natural-sounding clip per segment
    6. remix      ffmpeg + numpy  -> place clips at original timestamps, time-fit with atempo
    7. mux        ffmpeg          -> copy original video stream, attach dubbed audio

Usage
    python dub.py "https://www.youtube.com/watch?v=XXXXXXXXXXX"
    python dub.py URL --model large-v3 --bg-volume 0.15
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

SAMPLE_RATE = 24000          # edge-tts native rate; the dub track is built at this rate
ASR_RATE = 16000             # Whisper's native rate
SENTENCE_END = (".", "?", "!", "…", "。", "？", "！")
VOICES = {                   # (preferred, fallback)
    "male": ("en-US-AndrewNeural", "en-US-GuyNeural"),
    "female": ("en-US-AvaNeural", "en-US-JennyNeural"),
}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Progress:
    """Prints a line every `step` percent so long jobs show visible progress."""

    def __init__(self, label: str, step: int = 10):
        self.label, self.step, self.next_mark = label, step, step

    def update(self, fraction: float) -> None:
        pct = int(min(max(fraction, 0.0), 1.0) * 100)
        while pct >= self.next_mark and self.next_mark <= 100:
            log(f"  {self.label}: {self.next_mark}%")
            self.next_mark += self.step


def run(cmd: list[str], input_bytes: bytes | None = None) -> bytes:
    """Run a command, return stdout bytes; raise a readable error on failure."""
    proc = subprocess.run(cmd, input=input_bytes, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace")[-1500:]
        raise RuntimeError(f"Command failed: {' '.join(cmd[:4])} ...\n{tail}")
    return proc.stdout


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def safe_name(text: str) -> str:
    text = re.sub(r"[^\w\- ]+", "", text, flags=re.UNICODE).strip().replace(" ", "_")
    return text[:80] or "video"


def validate_media_url(url: str) -> str:
    url = url.strip()
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Provide a complete http:// or https:// media page or video URL.")
    return url


def check_dependencies() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        sys.exit(f"ERROR: {', '.join(missing)} not found on PATH. Install FFmpeg first "
                 "(https://ffmpeg.org/download.html).")
    for module, pip_name in (("yt_dlp", "yt-dlp"), ("faster_whisper", "faster-whisper"),
                             ("edge_tts", "edge-tts")):
        try:
            __import__(module)
        except ImportError:
            sys.exit(f"ERROR: Python package '{pip_name}' missing. Run: pip install -r requirements.txt")


@dataclass
class Segment:
    start: float
    end: float
    text: str                 # English text to be spoken
    src_text: str = ""        # original-language text (only filled in --polish mode)

    @property
    def duration(self) -> float:
        return self.end - self.start


# --------------------------------------------------------------------------- #
# Step 1 - download
# --------------------------------------------------------------------------- #
def download_video(url: str, work: Path, max_height: int) -> tuple[Path, str]:
    import yt_dlp

    meta_file = work / "source_meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta.get("url") == url and meta.get("file") and meta.get("title"):
            cached = work / meta["file"]
            if cached.is_file():
                log(f"  using cached download: {cached.name}")
                return cached, meta["title"]

    progress = Progress("download")

    def hook(d: dict) -> None:
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                progress.update(d.get("downloaded_bytes", 0) / total)

    # Prefer H.264 + AAC so the video stream can be copied into MP4 untouched.
    fmt = (f"bv*[height<={max_height}][vcodec^=avc1]+ba[ext=m4a]/"
           f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b")
    opts = {
        "format": fmt,
        "merge_output_format": "mp4",
        "outtmpl": str(work / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "retries": 5,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info:
                raise RuntimeError("The link did not resolve to a downloadable video.")

            candidates = [
                download.get("filepath")
                for download in info.get("requested_downloads", [])
                if download.get("filepath")
            ]
            candidates.extend((info.get("_filename"), ydl.prepare_filename(info),
                               str(work / "source.mp4")))
            path = next((Path(candidate) for candidate in candidates
                         if candidate and Path(candidate).is_file()), None)
            if path is None:
                raise RuntimeError(
                    "yt-dlp completed without producing a video file. "
                    "The link may not provide a downloadable video."
                )
    except yt_dlp.utils.DownloadError as exc:
        raise RuntimeError(
            "Could not download this link. It must be publicly accessible and supported "
            "by yt-dlp; private, DRM-protected, or unsupported pages cannot be processed. "
            f"Details: {exc}"
        ) from exc

    title = info.get("title") or "video"
    meta_file.write_text(json.dumps({"url": url, "file": path.name, "title": title}))
    return path, title


# --------------------------------------------------------------------------- #
# Step 2 - audio extraction and media info
# --------------------------------------------------------------------------- #
def extract_audio(video: Path, wav: Path) -> None:
    if wav.exists():
        return
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:a:0", "-vn",
         "-ac", "1", "-ar", str(ASR_RATE), "-c:a", "pcm_s16le", str(wav)])


def media_duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(path)])
    return float(out.decode().strip())


# --------------------------------------------------------------------------- #
# Step 3 - transcribe + translate
# --------------------------------------------------------------------------- #
def pick_device() -> str:
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def is_missing_cuda_library(exc: RuntimeError | OSError) -> bool:
    message = str(exc).lower()
    return (
        any(library in message for library in ("cublas", "cudnn", "cudart"))
        and any(phrase in message for phrase in ("not found", "cannot be loaded", "failed to load"))
    )


def run_whisper(wav: Path, model_name: str, task: str, language: str | None,
                device: str) -> tuple[list[Segment], str]:
    from faster_whisper import WhisperModel

    automatic_model = model_name == "auto"

    def transcribe_on(selected_device: str, selected_model: str) -> tuple[list[Segment], str]:
        log(f"  loading Whisper '{selected_model}' on {selected_device} "
            "(first run downloads the model)")
        model = WhisperModel(
            selected_model, device=selected_device,
            compute_type="float16" if selected_device == "cuda" else "int8",
        )
        seg_iter, info = model.transcribe(
            str(wav), task=task, language=language, beam_size=5, vad_filter=True,
            condition_on_previous_text=False,   # avoids repetition loops on long audio
        )
        log(f"  detected language: {info.language} "
            f"(p={info.language_probability:.2f}), task={task}")
        progress = Progress("transcribe")
        segments: list[Segment] = []
        for s in seg_iter:
            progress.update(s.end / max(info.duration, 1e-6))
            if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                continue                              # likely noise / hallucination
            segments.append(Segment(float(s.start), float(s.end), s.text.strip()))
        return segments, info.language

    selected_model = (
        ("large-v3" if device == "cuda" else "small") if automatic_model else model_name
    )
    try:
        return transcribe_on(device, selected_model)
    except (RuntimeError, OSError) as exc:
        if device != "cuda" or not is_missing_cuda_library(exc):
            raise
        fallback_model = "small" if automatic_model else model_name
        log(f"  CUDA libraries unavailable ({exc}); retrying transcription on CPU.")
        return transcribe_on("cpu", fallback_model)


def clean_segments(segments: list[Segment]) -> list[Segment]:
    """Drop empty lines and Whisper's repeated-hallucination loops."""
    out: list[Segment] = []
    for s in segments:
        if not re.search(r"\w", s.text) or s.end <= s.start:
            continue
        if len(out) >= 2 and s.text == out[-1].text == out[-2].text:
            continue
        out.append(s)
    return out


def merge_segments(segments: list[Segment], max_gap: float = 0.35,
                   max_len: float = 14.0) -> list[Segment]:
    """Join fragments into sentences so the TTS has natural prosody."""
    merged: list[Segment] = []
    for s in segments:
        if merged:
            p = merged[-1]
            if (s.start - p.end <= max_gap and not p.text.endswith(SENTENCE_END)
                    and s.end - p.start <= max_len):
                p.end = s.end
                p.text = f"{p.text} {s.text}".strip()
                p.src_text = f"{p.src_text} {s.src_text}".strip()
                continue
        merged.append(replace(s))
    return merged


def llm_translate(segments: list[Segment], source_lang: str, batch_size: int = 30) -> None:
    """Optional: refine translation with Claude (needs ANTHROPIC_API_KEY)."""
    import anthropic

    client = anthropic.Anthropic()
    system = (
        "You are a professional film-dubbing translator. Translate each numbered line "
        f"from {source_lang} into natural, idiomatic spoken English. Preserve meaning, tone "
        "and energy; do not translate word-for-word. Each line must be speakable in the "
        "given number of seconds (about 14 characters per second): tighten wording when "
        "needed but never drop key meaning. Reply with ONLY a JSON array of strings, one "
        "per input line, same order, same length."
    )
    progress = Progress("translate")
    for i in range(0, len(segments), batch_size):
        batch = segments[i:i + batch_size]
        payload = [{"id": n, "seconds": round(s.duration, 1), "text": s.src_text}
                   for n, s in enumerate(batch)]
        for attempt in range(4):
            try:
                resp = client.messages.create(
                    model="claude-sonnet-5-5", max_tokens=8000, system=system,
                    messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
                text = "".join(b.text for b in resp.content if b.type == "text")
                text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
                result = json.loads(text)
                if not (isinstance(result, list) and len(result) == len(batch)):
                    raise ValueError("wrong number of translated lines")
                for s, t in zip(batch, result):
                    s.text = str(t).strip()
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"LLM translation failed: {exc}") from exc
                time.sleep(2 ** attempt)
        progress.update(min(i + batch_size, len(segments)) / len(segments))


def write_srt(segments: list[Segment], path: Path) -> None:
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines = []
    for n, s in enumerate(segments, 1):
        lines += [str(n), f"{ts(s.start)} --> {ts(s.end)}", s.text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Step 4 - voice selection from the original speaker's pitch
# --------------------------------------------------------------------------- #
def estimate_f0(x: np.ndarray, sr: int = ASR_RATE) -> list[float]:
    """Autocorrelation pitch tracker. Returns F0 (Hz) for voiced frames."""
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 300), int(sr / 70)           # search 70-300 Hz
    f0s: list[float] = []
    for i in range(0, len(x) - frame, hop):
        f = x[i:i + frame] - x[i:i + frame].mean()
        if np.sqrt(np.mean(f ** 2)) < 0.01:
            continue                                # silence
        spec = np.fft.rfft(f, 2 * frame)
        ac = np.fft.irfft(spec * np.conj(spec))[:frame]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.5:                           # strongly periodic -> voiced
            f0s.append(sr / lag)
    return f0s


def detect_gender(wav: Path, segments: list[Segment]) -> str:
    """Median F0 over ~60 sampled segments: below 165 Hz -> male, else female."""
    picks = segments[:: max(1, len(segments) // 60)][:60]
    f0s: list[float] = []
    with wave.open(str(wav), "rb") as w:
        for s in picks:
            w.setpos(min(int(s.start * ASR_RATE), max(w.getnframes() - 1, 0)))
            raw = w.readframes(int(min(s.duration, 3.0) * ASR_RATE))
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            f0s += estimate_f0(x)
    if len(f0s) < 20:
        log("  not enough voiced audio to estimate pitch; defaulting to male voice")
        return "male"
    median = statistics.median(f0s)
    gender = "male" if median < 165 else "female"
    log(f"  median pitch {median:.0f} Hz -> {gender} voice")
    return gender


async def resolve_voice(preferred: str, fallback: str) -> str:
    import edge_tts
    try:
        names = {v["ShortName"] for v in await edge_tts.list_voices()}
    except Exception:
        return preferred
    return preferred if preferred in names else fallback


# --------------------------------------------------------------------------- #
# Step 5 - text to speech
# --------------------------------------------------------------------------- #
async def synthesize_all(segments: list[Segment], voice: str, tts_dir: Path,
                         concurrency: int = 8) -> None:
    import edge_tts

    tts_dir.mkdir(exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    progress, done = Progress("synthesize"), 0

    async def one(i: int, seg: Segment) -> None:
        nonlocal done
        out = tts_dir / f"{i:05d}.mp3"
        if not (out.exists() and out.stat().st_size > 0):
            async with sem:
                for attempt in range(5):
                    try:
                        tmp = out.with_suffix(".part")
                        await edge_tts.Communicate(seg.text, voice).save(str(tmp))
                        tmp.replace(out)
                        break
                    except Exception:
                        if attempt == 4:
                            raise
                        await asyncio.sleep(2 ** attempt)
        done += 1
        progress.update(done / len(segments))

    await asyncio.gather(*(one(i, s) for i, s in enumerate(segments)))


# --------------------------------------------------------------------------- #
# Step 6 - build the timed dub track
# --------------------------------------------------------------------------- #
def decode_pcm(path: Path) -> np.ndarray:
    raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le",
               "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"])
    return np.frombuffer(raw, dtype=np.int16)


def trim_silence(pcm: np.ndarray, threshold: int = 300) -> np.ndarray:
    loud = np.flatnonzero(np.abs(pcm.astype(np.int32)) > threshold)
    if loud.size == 0:
        return pcm
    pad = int(0.03 * SAMPLE_RATE)
    return pcm[max(loud[0] - pad, 0): loud[-1] + pad]


def time_stretch(pcm: np.ndarray, tempo: float) -> np.ndarray:
    """tempo > 1 speeds up, < 1 slows down (pitch preserved, ffmpeg atempo)."""
    raw = run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
               "-i", "pipe:0", "-filter:a", f"atempo={tempo:.4f}",
               "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "pipe:1"],
              input_bytes=pcm.tobytes())
    return np.frombuffer(raw, dtype=np.int16)


def build_dub_track(segments: list[Segment], tts_dir: Path, total_duration: float,
                    out_wav: Path, max_speedup: float = 1.45, min_slowdown: float = 0.88) -> dict:
    """
    Place each clip at its original timestamp.
      * clip longer than the time available -> speed up (capped at max_speedup)
      * clip much shorter than the original -> slow down slightly (floored at min_slowdown)
    A running cursor prevents two clips from ever overlapping; if a clip must start late,
    the delay is absorbed by the next natural pause.
    """
    n_samples = int((total_duration + 2) * SAMPLE_RATE)
    scratch = out_wav.with_suffix(".raw")
    track = np.memmap(scratch, dtype=np.int16, mode="w+", shape=(n_samples,))  # disk-backed: safe for 2 h+
    progress = Progress("remix")
    cursor, sped, slowed, max_drift = 0.0, 0, 0, 0.0

    for i, seg in enumerate(segments):
        pcm = trim_silence(decode_pcm(tts_dir / f"{i:05d}.mp3"))
        if pcm.size == 0:
            continue
        dur = pcm.size / SAMPLE_RATE
        start = max(seg.start, cursor)
        next_start = segments[i + 1].start if i + 1 < len(segments) else total_duration
        available = max(max(seg.end, next_start - 0.08) - start, 0.3)

        tempo = 1.0
        if dur > available:
            tempo = min(dur / available, max_speedup)
            sped += 1
        elif dur < seg.duration * min_slowdown:
            tempo = max(dur / seg.duration, min_slowdown)
            slowed += 1
        if abs(tempo - 1.0) > 0.02:
            pcm = time_stretch(pcm, tempo)

        s = int(start * SAMPLE_RATE)
        e = min(s + pcm.size, n_samples)
        if s < e:
            track[s:e] = pcm[: e - s]
        cursor = start + pcm.size / SAMPLE_RATE + 0.05
        max_drift = max(max_drift, start - seg.start)
        progress.update((i + 1) / len(segments))

    track.flush()
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        chunk = SAMPLE_RATE * 60
        for off in range(0, n_samples, chunk):
            w.writeframes(np.asarray(track[off:off + chunk]).tobytes())
    del track
    scratch.unlink(missing_ok=True)
    return {"segments": len(segments), "sped_up": sped, "slowed": slowed,
            "max_start_delay_s": round(max_drift, 2)}


# --------------------------------------------------------------------------- #
# Step 7 - mux
# --------------------------------------------------------------------------- #
def mux(video: Path, dub_wav: Path, out_path: Path, bg_volume: float) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(dub_wav)]
    if bg_volume > 0:
        # Keep original music/effects quietly underneath, ducked while the dub speaks.
        graph = (f"[0:a:0]volume={bg_volume}[bg];[1:a:0]aresample=44100,asplit=2[dub][sc];"
                 "[bg][sc]sidechaincompress=threshold=0.02:ratio=12:attack=10:release=400[duck];"
                 "[duck][dub]amix=inputs=2:duration=longest:normalize=0[aout]")
        cmd += ["-filter_complex", graph, "-map", "0:v:0", "-map", "[aout]"]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
            "-t", f"{media_duration(video):.3f}", "-movflags", "+faststart", str(out_path)]
    run(cmd)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dub a video from YouTube or another yt-dlp-supported site into English."
    )
    p.add_argument("url", nargs="?", help="Video URL (prompted if omitted)")
    p.add_argument("-o", "--out-dir", default="output", help="where the final video is saved")
    p.add_argument("--work-dir", default="work", help="cache folder (enables resume)")
    p.add_argument("--model", default="auto",
                   help="Whisper model: auto (large-v3 on GPU, small on CPU), tiny...large-v3")
    p.add_argument("--language", default=None, help="force source language code, e.g. de, fr, hi")
    p.add_argument("--voice", default=None, help="force an edge-tts voice, e.g. en-GB-RyanNeural")
    p.add_argument("--max-height", type=int, default=1080, help="max video height to download")
    p.add_argument("--bg-volume", type=float, default=0.0,
                   help="0 = replace audio (default); e.g. 0.15 keeps ducked original background")
    p.add_argument("--polish", action="store_true",
                   help="translate with Claude instead of Whisper (needs ANTHROPIC_API_KEY)")
    p.add_argument("--clean", action="store_true", help="delete the work folder when done")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    check_dependencies()
    url = args.url or input("Video URL: ").strip()
    if not url:
        sys.exit("ERROR: no URL given.")
    try:
        url = validate_media_url(url)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    work_root = Path(args.work_dir)
    work = work_root / hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    out_dir = Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    t_total = time.time()

    def stage(name: str):
        class _Stage:
            def __enter__(self_):
                log(f"=== {name} ===")
                self_.t = time.time()
            def __exit__(self_, *exc):
                timings[name] = round(time.time() - self_.t, 1)
        return _Stage()

    with stage("1/7 Download"):
        video, title = download_video(url, work, args.max_height)
        total = media_duration(video)
        log(f"  '{title}' - {fmt_duration(total)}")

    with stage("2/7 Extract audio"):
        wav = work / "audio16k.wav"
        extract_audio(video, wav)

    with stage("3/7 Transcribe + translate"):
        seg_file = work / "segments.json"
        if seg_file.exists():
            segments = [Segment(**d) for d in json.loads(seg_file.read_text())]
            log(f"  using cached segments ({len(segments)})")
        else:
            device = pick_device()
            if args.polish:
                segments, lang = run_whisper(wav, args.model, "transcribe", args.language, device)
                segments = merge_segments(clean_segments(segments))
                for s in segments:
                    s.src_text = s.text
                log(f"  translating {len(segments)} segments with Claude")
                llm_translate(segments, lang)
            else:
                segments, lang = run_whisper(wav, args.model, "translate", args.language, device)
                segments = merge_segments(clean_segments(segments))
            if lang == "en":
                log("  note: source audio is already English; output will be a re-voiced version")
            seg_file.write_text(json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1))
        if not segments:
            sys.exit("ERROR: no speech detected in this video.")
        write_srt(segments, work / "english_subtitles.srt")
        log(f"  {len(segments)} dubbing segments")

    with stage("4/7 Choose voice"):
        if args.voice:
            voice = args.voice
        else:
            gender = detect_gender(wav, segments)
            voice = asyncio.run(resolve_voice(*VOICES[gender]))
        log(f"  voice: {voice}")

    with stage("5/7 Synthesize speech"):
        asyncio.run(synthesize_all(segments, voice, work / "tts"))

    with stage("6/7 Remix timeline"):
        dub_wav = work / "dub_track.wav"
        stats = build_dub_track(segments, work / "tts", total, dub_wav)
        log(f"  {stats}")

    with stage("7/7 Mux final video"):
        final = out_dir / f"{safe_name(title)}_dubbed_en.mp4"
        mux(video, dub_wav, final, args.bg_volume)

    elapsed = time.time() - t_total
    timings["total"] = round(elapsed, 1)
    (out_dir / f"{final.stem}_report.json").write_text(json.dumps(
        {"url": url, "title": title, "video_length_s": round(total, 1),
         "processing_time": fmt_duration(elapsed), "timings_s": timings, "timeline": stats}, indent=2))
    log(f"DONE in {fmt_duration(elapsed)}  ->  {final}")
    if args.clean:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. Re-run the same command to resume from the cache.")
    except RuntimeError as exc:
        sys.exit(f"ERROR: {exc}")
