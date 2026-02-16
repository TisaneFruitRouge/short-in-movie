"""Frame matching using ORB feature detection — invariant to crop, zoom, and color."""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from utils.cache import load_features, save_features


@dataclass
class MatchResult:
    """A confirmed match between a short frame and a movie frame."""

    movie_timestamp: float
    short_timestamp: float
    good_matches: int  # number of good keypoint matches
    match_score: float  # ratio of good matches to total keypoints (0-1)


def _pil_to_gray(img: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a grayscale OpenCV array."""
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)


def compute_orb_features(
    frames: list[tuple[float, Image.Image]],
    n_features: int = 1000,
    progress_callback: Callable[[str, float], None] | None = None,
    label: str = "",
) -> list[tuple[float, list[cv2.KeyPoint] | None, np.ndarray | None]]:
    """Compute ORB keypoints and descriptors for each frame."""
    orb = cv2.ORB_create(nfeatures=n_features)
    results = []
    total = len(frames)
    for i, (timestamp, img) in enumerate(frames):
        gray = _pil_to_gray(img)
        kps, desc = orb.detectAndCompute(gray, None)
        kps_list = list(kps) if kps is not None else None
        results.append((timestamp, kps_list, desc))
        if progress_callback and i % 50 == 0:
            pct = (i / total) * 100
            progress_callback(f"Computing {label} features: {i}/{total}", pct)
    return results


def get_or_compute_features(
    frames: list[tuple[float, Image.Image]],
    video_path: Path,
    interval: float,
    frame_size: int,
    n_features: int,
    cache_dir: Path | None,
    progress_callback: Callable[[str, float], None] | None = None,
    label: str = "",
) -> list[tuple[float, list[cv2.KeyPoint] | None, np.ndarray | None]]:
    """Load features from cache if available, otherwise compute and save."""
    if cache_dir is not None:
        cached = load_features(cache_dir, video_path, interval, frame_size)
        if cached is not None:
            if progress_callback:
                progress_callback(
                    f"Loaded {label} features from cache ({len(cached)} frames)", 100
                )
            return cached

    features = compute_orb_features(frames, n_features, progress_callback, label)

    if cache_dir is not None:
        try:
            cache_path = save_features(
                cache_dir, video_path, interval, frame_size, features
            )
            size_mb = cache_path.stat().st_size / (1024 * 1024)
            if progress_callback:
                progress_callback(f"Cached {label} features ({size_mb:.1f} MB)", 100)
        except Exception:
            pass  # Cache write failure is not critical

    return features


def match_features(
    short_features: list[tuple[float, list[cv2.KeyPoint] | None, np.ndarray | None]],
    movie_features: list[tuple[float, list[cv2.KeyPoint] | None, np.ndarray | None]],
    min_good_matches: int = 15,
    ratio_threshold: float = 0.75,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[MatchResult]:
    """Match pre-computed features from short against movie.

    Args:
        short_features: ORB features from the short (timestamp, keypoints, descriptors).
        movie_features: ORB features from the movie (timestamp, keypoints, descriptors).
        min_good_matches: Minimum good keypoint matches to confirm.
        ratio_threshold: Lowe's ratio test threshold.
        progress_callback: Optional callback(message, percentage).
        cancel_event: Optional cancellation event.

    Returns:
        List of confirmed MatchResult objects.
    """
    # Filter out frames with no features
    valid_short = [
        (ts, kps, desc) for ts, kps, desc in short_features if desc is not None
    ]

    if not valid_short:
        if progress_callback:
            progress_callback("No features detected in short frames", 100)
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches: list[MatchResult] = []
    total_movie = len(movie_features)

    for m_idx, (m_ts, m_kps, m_desc) in enumerate(movie_features):
        if cancel_event and cancel_event.is_set():
            return []

        if m_desc is None:
            continue

        best_good_count = 0
        best_short_ts = 0.0
        best_score = 0.0

        for s_ts, s_kps, s_desc in valid_short:
            if s_desc is None:
                continue

            try:
                knn_matches = bf.knnMatch(m_desc, s_desc, k=2)
            except cv2.error:
                continue

            good = []
            for match_pair in knn_matches:
                if len(match_pair) == 2:
                    m1, m2 = match_pair
                    if m1.distance < ratio_threshold * m2.distance:
                        good.append(m1)

            if len(good) > best_good_count:
                best_good_count = len(good)
                best_short_ts = s_ts
                min_desc = min(len(m_desc), len(s_desc))
                best_score = len(good) / min_desc if min_desc > 0 else 0.0

        if best_good_count >= min_good_matches:
            matches.append(
                MatchResult(
                    movie_timestamp=m_ts,
                    short_timestamp=best_short_ts,
                    good_matches=best_good_count,
                    match_score=best_score,
                )
            )

        if progress_callback and m_idx % 20 == 0:
            pct = (m_idx / total_movie) * 100
            progress_callback(
                f"Matching: {m_idx}/{total_movie} movie frames, "
                f"{len(matches)} confirmed",
                pct,
            )

    if progress_callback:
        progress_callback(f"Matching complete: {len(matches)} confirmed matches", 100)

    return matches
