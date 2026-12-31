"""
Test for halo.models.l4 (issue #54).
"""

from __future__ import annotations
import numpy as np
import pytest
from halo.models.l4 import l4_relay

OVERLAP = np.array([0.0, 1.0, 3.0, 4.0])


def test_l4_relay_defaults_leave_overlap_unchanged() -> None:
    np.testing.assert_array_equal(l4_relay(OVERLAP), OVERLAP)


def test_l4_relay_applies_gain_then_background() -> None:
    drive = l4_relay(OVERLAP, gain=0.5, background=2.0)
    np.testing.assert_allclose(drive, [2.0, 2.5, 3.5, 4.0])


@pytest.mark.parametrize("kwargs", [{"gain": -1.0}, {"background": -1.0}])
def test_l4_relay_negative_values_raise(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be >=0"):
        l4_relay(OVERLAP, **kwargs)
