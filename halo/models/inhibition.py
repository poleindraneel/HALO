"""PV-like divisive inhibition: an alternate to k-winner-take-all.
Pure functions with no state, so the same drive vector can be given to both rules.
References
----------
Carandini & Heeger 2011 (divisive normalisation).
"""

from __future__ import annotations
import numpy as np

__all__ = ["calibrate_pv", "pv_inhibition", "pv_response"]


def pv_response(drive: np.ndarray, epsilon: float, pv_lambda: float = 1.0) -> np.ndarray:
    """Return the graded response ``r_i = d_i / (epsilon + pv_lambda * mean(d))``.

    The pool is the mean, so ``pv_lambda`` does not depend on the number of columns.
    Issue #47 writes it as a sum; both agree if its lambda is ``pv_lambda / n_columns``.

    Parameters
    ----------
    drive:
        Non-negative drive per column, shape ``(n_column,)``.
    epsilon:
        Absolute value in drive units,not the ratio stored in ``LaminarConfig``.
    pv_lambda:
        Weight of the pooled drive.
    """
    denominator = epsilon + pv_lambda * float(drive.mean())
    if denominator == 0.0:  # no drive and epsilon = 0 :silent, not 0/0 = NaN
        return np.zeros(drive.shape, dtype=float)
    return drive / denominator


def pv_inhibition(
    drive: np.ndarray, *, epsilon: float, theta: float, pv_lambda: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the PV rule: a Column is active if ``r_i>theta``.
    Returns
    -------
    tuple
        ``(mask,response)``: the boolean mask and the graded ``r_i``.

    """
    response = pv_response(drive, epsilon, pv_lambda)
    return response > theta, response


def calibrate_pv(
    reference_drives: np.ndarray, k: int, *, epsilon_ratio: float, pv_lambda: float = 1.0
) -> tuple[float, float]:
    """Return ``(epsilon, theta)`` so that on average *k* columns are active.

    Overlaps are integers, so many columns tie and one input rarely gives
    exactly *k*.  The average over all reference inputs is matched instead.

    Parameters
    ----------
    reference_drives:
        Drive per reference input,shape ``(n_inputs,n_columns)``.
    k:
        Target number of active columns, taken from the K-WTA baseline.
    epsilon_ratio :
        ``LaminarConfig.pv_epsilon_ratio``: epsilon relative to the mean drive.
    """
    epsilon = epsilon_ratio * float(reference_drives.mean())
    responses = np.array([pv_response(d, epsilon, pv_lambda) for d in reference_drives])

    levels = np.unique(responses)
    if levels.size < 2:
        raise ValueError("cannot calibrate theta: all reference responses are equal")
    # Candidates lie halfway between neighbouring responses value.
    candidates = (levels[:-1] + levels[1:]) / 2.0
    n_below = np.searchsorted(np.sort(responses, axis=None), candidates, side="right")
    mean_active = (responses.size - n_below) / len(responses)
    best = int(np.argmin(np.abs(mean_active - k)))
    return epsilon, float(candidates[best])
