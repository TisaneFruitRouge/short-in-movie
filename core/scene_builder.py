"""Build scenes from matched timestamps using gap-based clustering."""

from dataclasses import dataclass

from core.matcher import MatchResult


@dataclass
class Scene:
    """A continuous scene extracted from the movie."""

    start: float  # start time in seconds (with padding)
    end: float  # end time in seconds (with padding)
    raw_start: float  # start time before padding
    raw_end: float  # end time before padding
    match_count: int  # number of confirmed frame matches in this scene
    avg_score: float  # average match score of matches in this scene


def build_scenes(
    matches: list[MatchResult],
    gap_tolerance: float = 3.0,
    padding: float = 3.0,
    movie_duration: float = 0.0,
) -> list[Scene]:
    """Cluster matched timestamps into continuous scenes.

    Args:
        matches: List of confirmed frame matches.
        gap_tolerance: Maximum gap (seconds) between timestamps in the same scene.
        padding: Seconds of padding to add before/after each scene.
        movie_duration: Total movie duration for clamping.

    Returns:
        List of Scene objects sorted by start time.
    """
    if not matches:
        return []

    # Sort by movie timestamp
    sorted_matches = sorted(matches, key=lambda m: m.movie_timestamp)

    # Cluster by gap
    clusters: list[list[MatchResult]] = []
    current_cluster: list[MatchResult] = [sorted_matches[0]]

    for match in sorted_matches[1:]:
        if match.movie_timestamp - current_cluster[-1].movie_timestamp > gap_tolerance:
            clusters.append(current_cluster)
            current_cluster = [match]
        else:
            current_cluster.append(match)

    clusters.append(current_cluster)

    # Build scenes from clusters
    scenes: list[Scene] = []
    for cluster in clusters:
        raw_start = cluster[0].movie_timestamp
        raw_end = cluster[-1].movie_timestamp
        avg_score = sum(m.match_score for m in cluster) / len(cluster)

        start = max(0.0, raw_start - padding)
        end = raw_end + padding
        if movie_duration > 0:
            end = min(end, movie_duration)

        scenes.append(
            Scene(
                start=start,
                end=end,
                raw_start=raw_start,
                raw_end=raw_end,
                match_count=len(cluster),
                avg_score=avg_score,
            )
        )

    # Merge overlapping scenes
    merged: list[Scene] = [scenes[0]]
    for scene in scenes[1:]:
        prev = merged[-1]
        if scene.start <= prev.end:
            # Merge
            total_matches = prev.match_count + scene.match_count
            merged_avg = (
                prev.avg_score * prev.match_count + scene.avg_score * scene.match_count
            ) / total_matches
            merged[-1] = Scene(
                start=prev.start,
                end=max(prev.end, scene.end),
                raw_start=prev.raw_start,
                raw_end=max(prev.raw_end, scene.raw_end),
                match_count=total_matches,
                avg_score=merged_avg,
            )
        else:
            merged.append(scene)

    return merged
