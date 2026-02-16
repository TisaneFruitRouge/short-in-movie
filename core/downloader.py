"""YouTube short downloader using yt-dlp."""

import threading
from pathlib import Path
from typing import Callable

import yt_dlp


class DownloadError(Exception):
    """Raised when the YouTube download fails."""


def download_short(
    url: str,
    output_dir: Path,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download a YouTube short and return the path to the downloaded file.

    Args:
        url: YouTube short URL.
        output_dir: Directory to save the downloaded file.
        progress_callback: Optional callback(message, percentage).
        cancel_event: Optional threading event to cancel the download.

    Returns:
        Path to the downloaded MP4 file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(output_dir / "short.%(ext)s")

    downloaded_path: Path | None = None

    def progress_hook(d: dict) -> None:
        nonlocal downloaded_path
        if cancel_event and cancel_event.is_set():
            raise DownloadError("Download cancelled")

        status = d.get("status", "")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes", 0)
            if total > 0 and progress_callback:
                pct = (downloaded / total) * 100
                progress_callback(f"Downloading: {pct:.0f}%", pct)
        elif status == "finished":
            filename = d.get("filename", "")
            if filename:
                downloaded_path = Path(filename)
            if progress_callback:
                progress_callback("Download complete", 100)

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "progress_hooks": [progress_hook],
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            if progress_callback:
                progress_callback("Starting download...", 0)
            ydl.download([url])
    except Exception as e:
        if "cancelled" in str(e).lower():
            raise
        raise DownloadError(f"Failed to download video: {e}") from e

    # Find the downloaded file
    if downloaded_path and downloaded_path.exists():
        return downloaded_path

    # Fallback: look for the file in output_dir
    mp4_files = list(output_dir.glob("short.*"))
    if mp4_files:
        return mp4_files[0]

    raise DownloadError("Download completed but could not find the output file")
