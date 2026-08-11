"""Cosine similarity - measures the angle between two vectors in embedding space.

Returns a value from -1 to 1: 1 means identical direction, 0 means perpendicular
(unrelated), -1 means opposite. This is how we measure "closeness" in embedding
space - words with similar meanings have vectors pointing in similar directions.

Direct port of src/server/lib/math.ts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    mag_a = 0.0
    mag_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        mag_a += x * x
        mag_b += y * y
    denom = math.sqrt(mag_a) * math.sqrt(mag_b)
    if denom == 0:
        return 0.0
    return dot / denom
