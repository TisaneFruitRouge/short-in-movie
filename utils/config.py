"""Application configuration dataclass with all tuneable parameters."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AppConfig:
    # Frame sampling
    short_frame_interval: float = 0.4  # seconds between sampled frames in the short
    movie_frame_interval: float = 0.5  # seconds between sampled frames in the movie
    frame_size: int = 256  # resize frames to this square size for comparison

    # ORB feature matching
    min_good_matches: int = 15  # minimum good keypoint matches to confirm
    ratio_threshold: float = 0.75  # Lowe's ratio test threshold (0-1)
    n_features: int = 1000  # max ORB features per frame

    # Scene building
    gap_tolerance: float = 3.0  # seconds — gap larger than this starts a new scene
    padding: float = 3.0  # seconds of padding before/after each scene

    # Output
    output_dir: Path = field(default_factory=lambda: Path("output"))

    # Temp directory for downloaded shorts
    temp_dir: Path = field(default_factory=lambda: Path("temp"))

    # Cache directory for ORB features
    cache_dir: Path = field(default_factory=lambda: Path("cache"))
