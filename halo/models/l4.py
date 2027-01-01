"""
Layer 4 relay: turns feedforward overlap into a graded drive.
L4 does not select winners. Its output stays graded, so the inhibition rule that follows
has different levels to act on(issue #47).
"""

from __future__ import annotations
import numpy as np

__all__ = ["l4_relay"]


def l4_relay(overlap: np.ndarray, *, gain: float = 1.0, background: float = 0.0) -> np.ndarray:
    """
    Return the graded drive ``gain*overlap+background``.
    Parameters
    ----------
    overlap:
        Feedforward overlap per column, shape ``(n_columns,)``.
    gain:
        Input strength. Scales the overlap of a fixed input pattern.
    background:
        Non-specific drive, in overlap units, added equally to every column.
    """
    if gain < 0.0:
        raise ValueError(f"gain must be >=0,got{gain}")
    if background < 0.0:
        raise ValueError(f"background must be >=0, got {background}")
    return gain * overlap + background
