"""Choose the final N frames from everything collected across buckets.

The goal is a small set that is both high quality and pose-diverse. Diversity
comes first: taking the single best frame from each filled bucket guarantees the
enrollment covers frontal / left / right / up / down before it spends any slot
on a second frame of an already-covered pose. Only then are the remaining slots
filled by global score.

This matters because face recognition improves far more from one extra *angle*
than from a second, marginally-sharper frontal shot.
"""

from __future__ import annotations

from face_validation.enroll.collector import CapturedFrame


def select_frames(captured: list[CapturedFrame], n: int) -> list[CapturedFrame]:
    """Return up to `n` frames: pose diversity first, then global quality.

    Step 1 (diversity): take the single best frame from each bucket, buckets
    ordered by their best score, until every bucket is covered or `n` is reached.
    Step 2 (quality): fill any remaining slots with the highest-scoring frames
    left over, regardless of bucket.

    This guarantees, for example, that a strong second frame of LEFT beats a weak
    second frame of FRONTAL — the leftover slots go by score, not round-robin.

    If fewer than `n` frames exist, returns all of them. Never returns
    duplicates. Deterministic: ties broken by (bucket name, timestamp).
    """
    if n <= 0 or not captured:
        return []

    by_bucket: dict[str, list[CapturedFrame]] = {}
    for f in captured:
        by_bucket.setdefault(f.bucket, []).append(f)
    for frames in by_bucket.values():
        frames.sort(key=lambda f: (-f.score, f.bucket, f.timestamp))

    selected: list[CapturedFrame] = []
    chosen: set[int] = set()

    # Step 1: one best frame per bucket, strongest buckets first.
    for bucket in sorted(by_bucket, key=lambda b: (-by_bucket[b][0].score, b)):
        if len(selected) >= n:
            break
        best = by_bucket[bucket][0]
        selected.append(best)
        chosen.add(id(best))

    # Step 2: remaining slots by pure global score.
    if len(selected) < n:
        remaining = [f for f in captured if id(f) not in chosen]
        remaining.sort(key=lambda f: (-f.score, f.bucket, f.timestamp))
        for f in remaining:
            if len(selected) >= n:
                break
            selected.append(f)

    return selected
