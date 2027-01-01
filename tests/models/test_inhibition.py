"""Test for halo.model.inhibition (issue #54)."""

from __future__ import annotations
import numpy as np
import pytest
from halo.models.inhibition import calibrate_pv, pv_inhibition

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


def test_calibrate_pv_matches_hand_calculation() -> None:
    epsilon, theta = calibrate_pv(DRIVE[np.newaxis, :], k=2, epsilon_ratio=0.1)
    assert epsilon == pytest.approx(0.2)  # 0.1 * mean of 2
    assert theta == pytest.approx(2.0 / 2.2)  # halfway between 1 / 2.2 and 3 / 2.2


def test_calibrate_pv_matches_k_on_average_not_per_input() -> None:
    drives = np.array([[0.0, 4.0, 4.0, 4.0], [0.0, 0.0, 0.0, 4.0]])
    epsilon, theta = calibrate_pv(drives, k=2, epsilon_ratio=0.1)
    sizes = [pv_inhibition(d, epsilon=epsilon, theta=theta)[0].sum() for d in drives]
    assert sizes == [3, 1]


def test_calibrate_pv_ratio_keeps_theta_when_drive_scale_changes() -> None:
    epsilon, theta = calibrate_pv(DRIVE[np.newaxis, :], k=2, epsilon_ratio=0.1)
    epsilon_x5, theta_x5 = calibrate_pv(5 * DRIVE[np.newaxis, :], k=2, epsilon_ratio=0.1)
    assert epsilon_x5 == pytest.approx(5 * epsilon)
    assert theta_x5 == pytest.approx(theta)


def test_calibrate_pv_without_spread_raises() -> None:
    with pytest.raises(ValueError, match="cannot calibrate theta"):
        calibrate_pv(np.ones((2, 4)), k=2, epsilon_ratio=0.1)
