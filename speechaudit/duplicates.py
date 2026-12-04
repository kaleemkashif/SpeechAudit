"""Exact and near-duplicate detection (audio fingerprint voting + bit-error-rate verification)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import List

import numpy as np

from .audio import FP_HOP, FP_SR

FRAME_S = FP_HOP / FP_SR


def find_exact(records: List[dict]) -> List[List[int]]:
    """Groups of record indices with identical decoded audio (same PCM samples)."""
    groups = defaultdict(list)
    for i, r in enumerate(records):
        if "sha_pcm" in r and not r.get("all_zero"):
            groups[r["sha_pcm"]].append(i)
    return [g for g in groups.values() if len(g) > 1]


def _ber(a: np.ndarray, b: np.ndarray, lag: int):
    """Bit error rate between fingerprint a and b where a[t] <-> b[t+lag]. Returns (ber, n_frames)."""
    t0 = max(0, -lag)
    t1 = min(len(a), len(b) - lag)
    n = t1 - t0
    if n <= 0:
        return 1.0, 0
    x = np.bitwise_xor(a[t0:t1], b[t0 + lag : t1 + lag]).astype("<u4")
    return float(np.unpackbits(x.view(np.uint8)).sum()) / (n * 32), n


def find_near(
    records: List[dict],
    exact_pairs=frozenset(),
    min_votes: int = 8,
    min_frac: float = 0.05,
    ber_max: float = 0.35,
    min_overlap_s: float = 1.0,
    bucket_cap: int = 30,
) -> List[dict]:
    """Near-duplicates (re-encoded, gain-changed, slightly trimmed, or partial overlap).

    Returns list of {i, j, similarity, overlap_s}. Pairs already found as exact are skipped.
    """
    fps = [r.get("fp") for r in records]
    lists = [fp.tolist() if fp is not None and len(fp) else [] for fp in fps]
    index = defaultdict(list)
    for i, hs in enumerate(lists):
        for t, h in enumerate(hs):
            if h and len(index[h]) <= bucket_cap:
                index[h].append((i, t))
    out = []
    min_frames = int(np.ceil(min_overlap_s / FRAME_S))
    for i, hs in enumerate(lists):
        if not hs:
            continue
        votes = Counter()
        for t, h in enumerate(hs):
            bucket = index.get(h)
            if not bucket or len(bucket) > bucket_cap:
                continue
            for j, u in bucket:
                if j > i:
                    votes[(j, u - t)] += 1
        best = {}
        for (j, lag), v in votes.items():
            if j not in best or v > best[j][0]:
                best[j] = (v, lag)
        for j, (v, lag) in best.items():
            if (
                records[i].get("sha_pcm") == records[j].get("sha_pcm")
                and "sha_pcm" in records[i]
                or (i, j) in exact_pairs
            ):
                continue
            if v < max(min_votes, min_frac * min(len(hs), len(lists[j]))):
                continue
            ber, n = _ber(fps[i], fps[j], lag)
            if n >= min_frames and ber <= ber_max:
                out.append(
                    {
                        "i": i,
                        "j": j,
                        "similarity": round(1 - ber, 3),
                        "overlap_s": round(n * FRAME_S, 1),
                    }
                )
    return out
