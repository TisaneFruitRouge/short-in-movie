"""Cache ORB features (keypoints + descriptors) to disk to avoid re-extraction."""

import hashlib
import pickle
from pathlib import Path

import cv2
import numpy as np


def _file_cache_key(video_path: Path, interval: float, frame_size: int) -> str:
    """Generate a cache key from the file identity and extraction parameters.

    Uses file path + size + mtime so the cache auto-invalidates if the file changes.
    """
    stat = video_path.stat()
    raw = (
        f"{video_path.resolve()}|{stat.st_size}|{stat.st_mtime}|{interval}|{frame_size}"
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _serialize_keypoints(
    keypoints: list[cv2.KeyPoint],
) -> list[tuple[float, float, float, float, float, int, int]]:
    """Convert cv2.KeyPoint objects to serializable tuples."""
    return [
        (kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response, kp.octave, kp.class_id)
        for kp in keypoints
    ]


def _deserialize_keypoints(
    data: list[tuple[float, float, float, float, float, int, int]],
) -> list[cv2.KeyPoint]:
    """Restore cv2.KeyPoint objects from serialized tuples."""
    return [
        cv2.KeyPoint(
            x=d[0],
            y=d[1],
            size=d[2],
            angle=d[3],
            response=d[4],
            octave=d[5],
            class_id=d[6],
        )
        for d in data
    ]


def save_features(
    cache_dir: Path,
    video_path: Path,
    interval: float,
    frame_size: int,
    features: list[tuple[float, list[cv2.KeyPoint] | None, np.ndarray | None]],
) -> Path:
    """Save extracted ORB features to a cache file.

    Args:
        cache_dir: Directory to store cache files.
        video_path: Original video file (used for cache key).
        interval: Frame sampling interval used.
        frame_size: Frame size used for extraction.
        features: List of (timestamp, keypoints, descriptors) from the matcher.

    Returns:
        Path to the cache file.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _file_cache_key(video_path, interval, frame_size)
    cache_path = cache_dir / f"{video_path.stem}_{key}.pkl"

    # Convert to serializable format
    data = []
    for timestamp, kps, desc in features:
        serialized_kps = _serialize_keypoints(kps) if kps is not None else None
        desc_bytes = desc.tobytes() if desc is not None else None
        desc_shape = desc.shape if desc is not None else None
        data.append((timestamp, serialized_kps, desc_bytes, desc_shape))

    with open(cache_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    return cache_path


def load_features(
    cache_dir: Path,
    video_path: Path,
    interval: float,
    frame_size: int,
) -> list[tuple[float, list[cv2.KeyPoint] | None, np.ndarray | None]] | None:
    """Load cached ORB features if available.

    Returns None if no valid cache exists.
    """
    key = _file_cache_key(video_path, interval, frame_size)
    cache_path = cache_dir / f"{video_path.stem}_{key}.pkl"

    if not cache_path.exists():
        return None

    try:
        with open(cache_path, "rb") as f:
            data = pickle.load(f)

        features = []
        for timestamp, serialized_kps, desc_bytes, desc_shape in data:
            kps = (
                _deserialize_keypoints(serialized_kps)
                if serialized_kps is not None
                else None
            )
            desc = (
                np.frombuffer(desc_bytes, dtype=np.uint8).reshape(desc_shape)
                if desc_bytes is not None
                else None
            )
            features.append((timestamp, kps, desc))

        return features
    except Exception:
        # Corrupted cache — delete and return None
        cache_path.unlink(missing_ok=True)
        return None


def get_cache_size(cache_dir: Path) -> int:
    """Return total size of cache files in bytes."""
    if not cache_dir.exists():
        return 0
    return sum(f.stat().st_size for f in cache_dir.glob("*.pkl"))


def clear_cache(cache_dir: Path) -> int:
    """Delete all cache files. Returns number of files deleted."""
    if not cache_dir.exists():
        return 0
    count = 0
    for f in cache_dir.glob("*.pkl"):
        f.unlink()
        count += 1
    return count
