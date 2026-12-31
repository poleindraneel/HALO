"""Test for halo.model.inhibition (issue #54)."""

from __future__ import annotations
import numpy as np
import pytest
from halo.models.inhibition import pv_inhibition

DRIVE = np.array([0.0, 1.0, 3.0, 4.0])  # mean = 2


def test_pv_matches_hand_calculations() -> None:
    mask, response = pv_inhibition(DRIVE, epsilon=2.0, theta=0.5)
    np.testing.assert_allclose(response, [0.0, 0.25, 0.75, 1.0])  # d/(2+2)
    np.testing.assert_array_equal(mask, [False, False, True, True])


def test_pv_epsilon_zero_ignores_drive_strength() -> None:
    mask, response = pv_inhibition(DRIVE, epsilon=0.0, theta=1.0)
    mask_doubled, response_doubled = pv_inhibition(2 * DRIVE, epsilon=0.0, theta=1.0)
    np.testing.assert_allclose(response_doubled, response)
    np.testing.assert_array_equal(mask_doubled, mask)


def test_pv_epsilon_positive_responds_to_drive_strength() -> None:
    mask, response = pv_inhibition(DRIVE, epsilon=2.0, theta=0.8)
    mask_doubled, response_doubled = pv_inhibition(2 * DRIVE, epsilon=2.0, theta=0.8)
    driven = DRIVE > 0
    assert (response_doubled[driven] > response[driven]).all()
    assert mask.sum() == 1
    assert mask_doubled.sum() == 2


def test_pv_added_background_shrinks_the_active_set() -> None:
    mask, _ = pv_inhibition(DRIVE, epsilon=0.2, theta=1.3)
    mask_background, _ = pv_inhibition(DRIVE + 2.0, epsilon=0.2, theta=1.3)
    assert mask.sum() == 2
    assert mask_background.sum() == 1


@pytest.mark.parametrize("epsilon", [0.0, 0.2])
def test_pv_zero_drive_activates_nothing(epsilon: float) -> None:
    mask, response = pv_inhibition(np.zeros(4), epsilon=epsilon, theta=1.0)
    assert mask.sum() == 0
    np.testing.assert_array_equal(response, np.zeros(4))
