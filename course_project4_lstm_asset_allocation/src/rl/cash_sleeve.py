"""Cash-to-SHY anchor conversion for isolated improved-RL research variants."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from src.rl.common import ASSET_ORDER


def cash_to_shy_anchor(normalized8weights: Sequence[float] | Mapping[str, float]) -> np.ndarray:
    """Return a seven-ETF anchor, transferring CASH weight to SHY only.

    The six ETF weights before SHY are copied unchanged.  Existing SHY weight
    is retained and CASH is added to it.  An all-CASH allocation therefore
    becomes 100% SHY.  The input must be a normalized, finite, long-only vector
    in ``ASSET_ORDER`` (or a mapping containing all canonical assets).
    """
    if isinstance(normalized8weights, Mapping):
        try:
            values = [normalized8weights[name] for name in ASSET_ORDER]
        except KeyError as exc:
            raise ValueError("weights mapping must contain every asset in canonical order") from exc
    else:
        values = normalized8weights

    weights = np.asarray(values, dtype=np.float64)
    if weights.shape != (len(ASSET_ORDER),) or not np.isfinite(weights).all():
        raise ValueError("weights must contain eight finite values")
    if np.any(weights < 0.0) or np.any(weights > 1.0):
        raise ValueError("weights must be between zero and one")
    if abs(float(weights.sum()) - 1.0) > 1e-6:
        raise ValueError("weights must be normalized to sum to one")

    anchor = weights[:7].copy()
    anchor[ASSET_ORDER.index("SHY")] += weights[ASSET_ORDER.index("CASH")]
    return anchor
