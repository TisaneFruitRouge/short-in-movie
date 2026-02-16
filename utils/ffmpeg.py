"""Low-level ffmpeg / ffprobe subprocess helpers."""

import json
import platform
import shutil
import subprocess
from pathlib import Path


class FFmpegError(Exception):
    """Raised when ffmpeg or ffprobe fails."""


def _install_hint() -> str:
    """Return a platform-specific install hint for ffmpeg."""
    system = platform.system()
    if system == "Darwin":
        return "Install with: brew install ffmpeg"
    elif system == "Windows":
        return "Download from https://www.gyan.dev/ffmpeg/builds/ and add to PATH"
    else:
        return "Install with: sudo apt install ffmpeg  (or equivalent)"


def check_ffmpeg() -> None:
    """Verify ffmpeg and ffprobe are available on PATH."""
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if path is None:
            raise FFmpegError(f"{tool} not found on PATH. {_install_hint()}")
        # Quick sanity check — catches broken dylib / DLL issues
        result = subprocess.run(
            [tool, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise FFmpegError(
                f"{tool} is installed but broken:\n{result.stderr}\n{_install_hint()}"
            )


def get_duration(video_path: Path) -> float:
    """Return the duration of a video file in seconds."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {video_path}: {result.stderr}")

    data = json.loads(result.stdout)
    try:
        return float(data["format"]["duration"])
    except (KeyError, ValueError) as e:
        raise FFmpegError(f"Could not read duration from {video_path}") from e


def get_video_info(video_path: Path) -> dict:
    """Return video stream info (width, height, codec, fps)."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "v:0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {video_path}: {result.stderr}")

    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise FFmpegError(f"No video stream found in {video_path}")

    stream = data["streams"][0]
    return {
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "codec": stream.get("codec_name", "unknown"),
    }


def detect_hwaccel() -> str | None:
    """Detect available hardware acceleration.

    Checks ffmpeg's supported hwaccels and returns the best one for the
    current platform:
      - macOS: videotoolbox (Apple Silicon / Intel media engine)
      - Windows: d3d11va (DirectX 11), dxva2 (DirectX 9), or cuda (NVIDIA)
      - Linux: cuda (NVIDIA), vaapi (Intel/AMD)

    Returns the hwaccel name or None if unavailable.
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None

        output = result.stdout.lower()

        system = platform.system()
        if system == "Darwin":
            preference = ("videotoolbox",)
        elif system == "Windows":
            # d3d11va is preferred (modern, works on all GPUs including Intel iGPU)
            # cuda is NVIDIA-only but very fast
            # dxva2 is the legacy fallback
            preference = ("d3d11va", "cuda", "dxva2")
        else:
            preference = ("cuda", "vaapi")

        for accel in preference:
            if accel in output:
                return accel
    except Exception:
        pass
    return None


def extract_scene(
    input_path: Path,
    output_path: Path,
    start: float,
    end: float,
) -> None:
    """Extract a scene from a video with stream-copied video and AAC 256k audio.

    Handles containers with problematic streams (PGS subtitles, etc.) by
    explicitly mapping only the first video and audio streams.
    """
    duration = end - start
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{duration:.3f}",
        # Map only first video and first audio — skip subtitles/data/attachments
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        # Video: stream copy but fix HEVC tag for Apple compatibility
        "-c:v",
        "copy",
        "-tag:v",
        "hvc1",
        # Audio: AAC 256k stereo (downmix surround for broad compatibility)
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        "-avoid_negative_ts",
        "make_zero",
        # Drop any extra data streams that sneak through
        "-dn",
        "-y",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        # Filter out noisy warnings to show only the actual error
        stderr_lines = result.stderr.strip().splitlines()
        error_lines = [
            l
            for l in stderr_lines
            if not l.startswith("[matroska") and "Consider increasing" not in l
        ]
        error_msg = (
            "\n".join(error_lines[-20:]) if error_lines else result.stderr[-500:]
        )
        raise FFmpegError(f"Scene extraction failed:\n{error_msg}")
