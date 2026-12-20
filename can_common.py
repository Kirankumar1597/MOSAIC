from __future__ import annotations
from collections import Counter, namedtuple
from typing import Iterable
import math
import numpy as np

Event = namedtuple("Event", "timestamp_s channel_key length_bytes payload")
COMMON_WINDOW_FEATURES = tuple(range(12))


def validate_feature_matrix(x, names, tag):
    assert x.shape[-1] == len(names) and np.isfinite(x).all()


def _normalised_entropy(counts: Iterable[int]) -> float:
    array = np.asarray(list(counts), dtype=np.float64)
    if array.size <= 1 or array.sum() <= 0:
        return 0.0
    probability = array / array.sum()
    entropy = -(probability * np.log2(probability)).sum()
    return float(entropy / math.log2(array.size))


def _pair_statistics(events: list[Event]) -> tuple[int, float, float]:
    previous: dict[tuple[str, ...], bytes] = {}
    pairs = changes = 0
    hamming = 0.0
    for event in events:
        if not event.payload:
            continue
        prior = previous.get(event.channel_key)
        if prior is not None:
            denominator = max(len(prior), len(event.payload))
            if denominator:
                common = min(len(prior), len(event.payload))
                mismatches = sum(a != b for a, b in zip(prior[:common], event.payload[:common]))
                mismatches += abs(len(prior) - len(event.payload))
                hamming += mismatches / denominator
                changes += prior != event.payload
                pairs += 1
        previous[event.channel_key] = event.payload
    if not pairs:
        return 0, 0.0, 0.0
    return pairs, changes / pairs, hamming / pairs


def common_window_features(events: list[Event]) -> tuple[np.ndarray, int]:
    """Return the frozen 12-D common view and payload-pair support."""
    if not events:
        return np.zeros(len(COMMON_WINDOW_FEATURES), dtype=np.float32), 0
    timestamps = np.asarray([event.timestamp_s for event in events], dtype=np.float64)
    lengths = np.asarray([event.length_bytes for event in events], dtype=np.float64)
    iat_ms = np.diff(timestamps) * 1000.0
    if iat_ms.size:
        iat_mean = max(0.0, float(iat_ms.mean()))
        iat_std = float(iat_ms.std())
        iat_p95 = float(np.percentile(iat_ms, 95))
        iat_cv = iat_std / iat_mean if iat_mean > 0 else 0.0
    else:
        iat_mean = iat_std = iat_p95 = iat_cv = 0.0
    channel_counts = Counter(event.channel_key for event in events)
    pair_count, change_rate, hamming_mean = _pair_statistics(events)
    values = np.asarray(
        [
            np.log1p(len(events)),
            np.log1p(lengths.sum()),
            np.log1p(lengths.mean()),
            np.log1p(lengths.std()),
            np.log1p(iat_mean),
            np.log1p(iat_std),
            np.log1p(iat_p95),
            np.log1p(iat_cv),
            np.log1p(len(channel_counts)),
            _normalised_entropy(channel_counts.values()),
            change_rate,
            hamming_mean,
        ],
        dtype=np.float32,
    )
    validate_feature_matrix(values[None, :], COMMON_WINDOW_FEATURES, "common_window")
    return values, pair_count
