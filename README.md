# Short in Movie — Scene Extractor

A desktop application that finds scenes from a YouTube Short within a full movie and extracts them as separate MP4 files.

## How It Works

1. **Input** a local movie file (MP4) and a YouTube Short URL
2. The app **downloads** the short via yt-dlp
3. **Frames are sampled** from both the short and the movie at configurable intervals
4. A **two-pass matching algorithm** identifies matching scenes:
   - **Pass 1 (pHash)**: Fast perceptual hashing filters candidates by visual similarity
   - **Pass 2 (SSIM)**: Structural similarity verification confirms matches
5. Matched timestamps are **clustered into scenes** with configurable gap tolerance
6. Each scene is **exported** as a separate MP4 file with the original video quality and AAC 256kb/s audio

## Requirements

- Python 3.10+
- ffmpeg and ffprobe on PATH (`brew install ffmpeg`)
- Tkinter (included with Python on macOS)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Usage

```bash
make run
```

Or directly:

```bash
python main.py
```

## Settings

| Setting | Default | Description |
|---------|---------|-------------|
| Confidence (SSIM) | 0.55 | Minimum similarity score (0.30–0.90). Lower = more matches |
| Frame interval | 0.4s | How often frames are sampled from videos |
| Padding | 3.0s | Extra seconds added before/after each extracted scene |
| Gap tolerance | 3.0s | Maximum gap between matches to be considered the same scene |

## Output

Extracted scenes are saved as `scene_001.mp4`, `scene_002.mp4`, etc. in the output folder (default: `./output/`).

All output files use:
- **Video**: Stream copy (original quality and resolution)
- **Audio**: AAC 256kb/s
