# Automated Video Dubbing (video URL -> English dub)

One script, `dub.py`. Give it a video URL from YouTube or another site supported by yt-dlp,
and it produces the same video with natural English audio.

## Setup
```bash
# 1. FFmpeg >= 4.4 (ffmpeg + ffprobe on PATH)
#    Windows: winget install ffmpeg   |  macOS: brew install ffmpeg  |  Linux: sudo apt install ffmpeg
# 2. Python 3.10+
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python dub.py "https://www.youtube.com/watch?v=VIDEO_ID"
python dub.py "https://another-supported-site.example/video/..."
python dub.py URL --model large-v3                # best accuracy (GPU recommended)
python dub.py URL --bg-volume 0.15                # keep original music/effects, ducked under the dub
python dub.py URL --polish                        # Claude translation (export ANTHROPIC_API_KEY first)
python dub.py URL --voice en-GB-RyanNeural        # force a voice
```
Output: `output/<title>_dubbed_en.mp4` + `output/<title>_dubbed_en_report.json`
(per-stage timings and total processing time, which the submission asks for).
`work/` holds per-URL caches, so different links cannot reuse one another's downloads or
transcripts, and a crashed or interrupted run **resumes** when you re-run the same command.
The English script is saved as `work/<url-hash>/english_subtitles.srt`, handy for reviewing
translation quality.

## Architecture
| Step | Tool | What happens |
|---|---|---|
| 1 Download | yt-dlp | Supports YouTube and other yt-dlp extractors; prefers H.264 + AAC (<=1080p) so the video stream can be copied, not re-encoded |
| 2 Extract | ffmpeg | 16 kHz mono WAV for ASR |
| 3 Transcribe + translate | faster-whisper | `task="translate"` gives timestamped English segments for any language; VAD filter and `condition_on_previous_text=False` prevent silence hallucinations and repetition loops on long audio. Segments are then cleaned and merged into full sentences |
| 4 Voice | numpy | Autocorrelation pitch tracker over ~60 sampled segments; median F0 < 165 Hz -> male voice, else female |
| 5 Synthesize | edge-tts | Neural voices, 8 concurrent requests, retries with backoff, per-clip cache |
| 6 Remix | numpy + ffmpeg atempo | Each clip is placed at its original timestamp (see below) |
| 7 Mux | ffmpeg | `-c:v copy` (no visual re-encode), AAC audio, duration pinned to the source |

### Timing strategy
For each clip: if the English speech is longer than the time available (until the next
segment starts) it is sped up with `atempo`, capped at 1.45x so it stays intelligible; if it is
much shorter than the original it is slowed down slightly (floor 0.88x). A cursor guarantees
clips never overlap; any unavoidable delay is absorbed by the next natural pause.
The track is built in a disk-backed array so a 2-hour video needs little RAM.

## Design decisions
- **faster-whisper** over openai-whisper: ~4x faster and lower memory, which matters for the 2 h video.
- **Whisper translate** as the default: one pass gives translation and timestamps together.
  `--polish` swaps in a Claude translation (transcribe, then translate with per-line time budgets)
  for more natural phrasing.
- **Sentence merging** before TTS: fragments spoken separately sound choppy.
- **Caching everywhere** (download, segments, TTS clips): long jobs are resumable.
- **Lazy imports + readable errors**: a missing tool gives a clear message, not a stack trace.

## Supported links and limitations
- The link must be a complete `http://` or `https://` URL for a video page or direct video file
  that yt-dlp can download. This does not mean every webpage on the internet is supported.
- The source must be publicly accessible; private, DRM-protected, login-gated, or unsupported
  pages may not work. The source also needs a video stream and audio that FFmpeg can read.
- CUDA is used when available. If its cuBLAS/cuDNN runtime libraries cannot load, transcription
  retries on CPU instead (slower; `--model auto` uses the smaller `small` model on CPU).
- One voice per video (gender chosen from pitch); no diarization or voice cloning (stretch goal).
- Whisper translation quality is lower for some languages; `--polish` helps. For Indian languages
  IndicTrans2 could be added as another translator.
- Very fast speakers can force the 1.45x cap, causing slight drift that recovers at pauses.
- Sites change often: if yt-dlp fails, run `pip install -U yt-dlp` (it may also need Deno or Node.js installed).

## Submission checklist
1. Run on a ~30 min video and a ~2 h video (GPU strongly recommended: Colab/Kaggle free T4 works).
   Note the `processing_time` from each `_report.json`.
2. Upload both dubbed outputs to Google Drive -> "Anyone with the link can view".
3. Record a 2-minute walkthrough (suggested script below) and upload it the same way.
4. Email careers@idealabsdigital.com with: for each video, source link + dubbed link + processing time;
   the walkthrough link; and the code (GitHub link or zip).

### 2-minute walkthrough script
- 0:00 Problem and one-line result (play 10 s of a dub next to the original).
- 0:20 Architecture: the 7 steps above, one sentence each.
- 1:00 Decisions: faster-whisper, sentence merging, atempo with cap, stream-copy mux, caching/resume.
- 1:40 Limitations and what you would do next (diarization + XTTS voice cloning).

### Email template
> Subject: Automated Video Dubbing Assignment - <Your Name>
>
> Hi team, my submission:
> - 30 min video: source <link> | dubbed <link> | processed in <time>
> - 2 h video: source <link> | dubbed <link> | processed in <time>
> - Walkthrough (2 min): <link>
> - Code: <GitHub link>
>
> Thanks, <Name>
