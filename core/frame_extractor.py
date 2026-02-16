"""Extract frames from video files using ffmpeg pipes, with parallel chunking and GPU support."""

import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from utils.ffmpeg import FFmpegError, detect_hwaccel, get_duration

# Detect GPU support once at import time
_HWACCEL: str | None = None
_HWACCEL_CHECKED = False


def _get_hwaccel() -> str | None:
    """Lazy-detect hardware acceleration (cached after first call)."""
    global _HWACCEL, _HWACCEL_CHECKED
    if not _HWACCEL_CHECKED:
        _HWACCEL = detect_hwaccel()
        _HWACCEL_CHECKED = True
    return _HWACCEL


def _build_ffmpeg_cmd(
    video_path: Path,
    start: float,
    chunk_duration: float,
    interval: float,
    frame_size: int,
    use_hwaccel: bool,
) -> list[str]:
    """Build the ffmpeg command with optional hardware acceleration."""
    cmd = ["ffmpeg", "-nostdin"]

    if use_hwaccel:
        hwaccel = _get_hwaccel()
        if hwaccel:
            cmd += ["-hwaccel", hwaccel]

    cmd += [
        "-ss",
        f"{start:.3f}",
        "-noaccurate_seek",
        "-t",
        f"{chunk_duration:.3f}",
        "-i",
        str(video_path),
        "-vf",
        (
            f"scale={frame_size}:{frame_size}"
            f":force_original_aspect_ratio=increase,"
            f"crop={frame_size}:{frame_size},"
            f"fps=1/{interval}"
        ),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-v",
        "quiet",
        "-",
    ]
    return cmd


def _extract_chunk(
    video_path: Path,
    start: float,
    end: float,
    interval: float,
    frame_size: int,
    cancel_event: threading.Event | None,
    on_frame: Callable[[], None] | None = None,
    use_hwaccel: bool = True,
) -> list[tuple[float, Image.Image]]:
    """Extract frames from a single time segment of the video."""
    chunk_duration = end - start

    cmd = _build_ffmpeg_cmd(
        video_path,
        start,
        chunk_duration,
        interval,
        frame_size,
        use_hwaccel,
    )

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    frames: list[tuple[float, Image.Image]] = []
    bytes_per_frame = frame_size * frame_size * 3
    frame_idx = 0

    try:
        while True:
            if cancel_event and cancel_event.is_set():
                process.kill()
                return []

            raw = process.stdout.read(bytes_per_frame)
            if len(raw) < bytes_per_frame:
                break

            arr = np.frombuffer(raw, dtype=np.uint8).reshape(
                (frame_size, frame_size, 3)
            )
            img = Image.fromarray(arr)
            timestamp = start + frame_idx * interval
            frames.append((timestamp, img))
            frame_idx += 1

            if on_frame:
                on_frame()
    finally:
        process.stdout.close()
        process.wait()

    # If hwaccel failed (no frames, non-zero exit), retry without it
    if not frames and use_hwaccel and process.returncode != 0:
        return _extract_chunk(
            video_path,
            start,
            end,
            interval,
            frame_size,
            cancel_event,
            on_frame,
            use_hwaccel=False,
        )

    return frames


class _ProgressTracker:
    """Thread-safe progress tracker with time-based throttling."""

    def __init__(
        self,
        total_frames: int,
        progress_callback: Callable[[str, float], None],
        min_update_interval: float = 0.15,
    ):
        self._count = 0
        self._total = total_frames
        self._callback = progress_callback
        self._min_interval = min_update_interval
        self._last_update = 0.0
        self._lock = threading.Lock()

    def increment(self) -> None:
        with self._lock:
            self._count += 1
            now = time.monotonic()
            if (
                now - self._last_update >= self._min_interval
            ) or self._count == self._total:
                self._last_update = now
                pct = min((self._count / self._total) * 100, 100)
                self._callback(
                    f"Extracting frames: {self._count}/{self._total}",
                    pct,
                )


def extract_frames(
    video_path: Path,
    interval: float,
    frame_size: int = 256,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_workers: int | None = None,
) -> list[tuple[float, Image.Image]]:
    """Extract frames from a video at regular intervals.

    Uses parallel ffmpeg processes with hardware-accelerated decoding when
    available (VideoToolbox on macOS, CUDA on NVIDIA, VAAPI on Linux).
    Falls back to CPU decoding automatically.

    Args:
        video_path: Path to the video file.
        interval: Seconds between extracted frames.
        frame_size: Resize frames to this square size.
        progress_callback: Optional callback(message, percentage).
        cancel_event: Optional threading event to cancel extraction.
        max_workers: Number of parallel ffmpeg processes (defaults to min(4, cpu_count)).

    Returns:
        List of (timestamp_seconds, PIL.Image) tuples sorted by timestamp.
    """
    duration = get_duration(video_path)
    total_frames = int(duration / interval) + 1

    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, 4)

    # Detect GPU and log it
    hwaccel = _get_hwaccel()
    use_hw = hwaccel is not None
    if progress_callback:
        if hwaccel:
            progress_callback(f"Using GPU acceleration: {hwaccel}", 0)
        else:
            progress_callback("No GPU acceleration available, using CPU", 0)

    # For short videos (< 30s), single process is fine
    if duration < 30 or max_workers <= 1:
        tracker = None
        if progress_callback:
            tracker = _ProgressTracker(total_frames, progress_callback)

        frames = _extract_chunk(
            video_path,
            0.0,
            duration,
            interval,
            frame_size,
            cancel_event,
            on_frame=tracker.increment if tracker else None,
            use_hwaccel=use_hw,
        )

        if progress_callback:
            progress_callback(f"Extracted {len(frames)} frames", 100)
        return frames

    # With GPU decoding, fewer parallel processes are better since the GPU
    # hardware decoder has limited sessions. 2 workers is ideal for GPU,
    # 4 for CPU-only.
    if use_hw:
        max_workers = min(max_workers, 2)

    # Split into chunks
    chunk_duration = duration / max_workers
    chunks: list[tuple[float, float]] = []
    for i in range(max_workers):
        chunk_start = i * chunk_duration
        chunk_end = min((i + 1) * chunk_duration, duration)
        chunks.append((chunk_start, chunk_end))

    tracker = None
    if progress_callback:
        accel_label = f" ({hwaccel})" if hwaccel else ""
        progress_callback(
            f"Extracting frames: {max_workers} workers{accel_label}...", 0
        )
        tracker = _ProgressTracker(total_frames, progress_callback)

    all_frames: list[tuple[float, Image.Image]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _extract_chunk,
                video_path,
                start,
                end,
                interval,
                frame_size,
                cancel_event,
                on_frame=tracker.increment if tracker else None,
                use_hwaccel=use_hw,
            ): (start, end)
            for start, end in chunks
        }

        for future in as_completed(futures):
            if cancel_event and cancel_event.is_set():
                executor.shutdown(wait=False, cancel_futures=True)
                raise FFmpegError("Frame extraction cancelled")

            chunk_frames = future.result()
            all_frames.extend(chunk_frames)

    all_frames.sort(key=lambda x: x[0])

    if progress_callback:
        progress_callback(f"Extracted {len(all_frames)} frames", 100)

    return all_frames
