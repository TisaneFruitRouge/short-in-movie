"""Export matched scenes from the movie as separate MP4 files."""

import threading
from pathlib import Path
from typing import Callable

from core.scene_builder import Scene
from utils.ffmpeg import extract_scene


def export_scenes(
    movie_path: Path,
    scenes: list[Scene],
    output_dir: Path,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[Path]:
    """Export each scene as a separate MP4 file.

    Args:
        movie_path: Path to the source movie.
        scenes: List of Scene objects to export.
        output_dir: Directory to save exported scenes.
        progress_callback: Optional callback(message, percentage).
        cancel_event: Optional cancellation event.

    Returns:
        List of paths to exported scene files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    total = len(scenes)

    for i, scene in enumerate(scenes, 1):
        if cancel_event and cancel_event.is_set():
            return exported

        output_path = output_dir / f"scene_{i:03d}.mp4"

        if progress_callback:
            duration = scene.end - scene.start
            progress_callback(
                f"Exporting scene {i}/{total} "
                f"({scene.start:.1f}s - {scene.end:.1f}s, {duration:.1f}s)",
                ((i - 1) / total) * 100,
            )

        extract_scene(movie_path, output_path, scene.start, scene.end)
        exported.append(output_path)

        if progress_callback:
            progress_callback(
                f"Exported scene {i}/{total}",
                (i / total) * 100,
            )

    return exported
