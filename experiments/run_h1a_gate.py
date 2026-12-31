"""H1a gate: PV divisive inhibition against k-WTA on the same drive (issue #54).

Learning and boosting stay off: only _compute_drive() is used, never encode() or learn().

Usage
-----
    python experiments/run_h1a_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from halo.config.loader import load_config
from halo.config.schema import HALOConfig
from halo.encoders.scalar import ScalarEncoder
from halo.models.cortical_unit import CorticalUnit
from halo.models.inhibition import pv_inhibition
from halo.models.l4 import l4_relay

SEEDS = range(10)
GAINS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
BACKGROUNDS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)

# One result: (test name, level, PV sizes per input, k-WTA sizes per input)
Row = tuple[str, float, np.ndarray, np.ndarray]


def encode_values(config: HALOConfig, values: np.ndarray) -> np.ndarray:
    """Encode scalar values with the encoder from the config."""
    enc = config.encoder
    encoder = ScalarEncoder(n=enc.n, w=enc.w, min_val=enc.min_val, max_val=enc.max_val)
    return np.array([encoder.encode(value).bits for value in values])


def compute_drives(unit: CorticalUnit, inputs: np.ndarray) -> np.ndarray:
    return np.array([unit._compute_drive(x)[0] for x in inputs])


def measure(unit: CorticalUnit, drives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply both rules to the same drives and count the active columns."""
    pv = [
        pv_inhibition(
            drive,
            epsilon=unit._pv_epsilon,
            theta=unit._pv_theta,
            pv_lambda=unit._laminar.pv_lambda,
        )[0].sum()
        for drive in drives
    ]
    kwta = [unit._winner_take_all(drive, unit._k).sum() for drive in drives]
    return np.array(pv), np.array(kwta)


def run_seed(config: HALOConfig, seed: int) -> list[Row]:
    """Calibrate once on the lower input range, then test on the upper range."""
    unit = CorticalUnit(
        unit_id=f"gate_{seed}",
        config=config.cortical,
        rng=np.random.default_rng(seed),
        input_dim=config.n_input_dim,
        laminar=config.laminar,
    )
    unit.calibrate_inhibition(encode_values(config, np.linspace(0.0, 0.45, 50)))
    drives = compute_drives(unit, encode_values(config, np.linspace(0.55, 1.0, 50)))

    rows: list[Row] = []
    for gain in GAINS:
        rows.append(("gain", gain, *measure(unit, l4_relay(drives, gain=gain))))
    for background in BACKGROUNDS:
        rows.append(
            ("background", background, *measure(unit, l4_relay(drives, background=background)))
        )
    return rows


def print_table(rows: list[Row]) -> None:
    """Print the mean size and the share of empty assemblies over all seeds and inputs."""
    print(
        f"{'test':<12}{'level':>7}{'PV size':>10}{'PV empty':>10}"
        f"{'kWTA size':>11}{'kWTA empty':>12}"
    )
    for test, level in dict.fromkeys((row[0], row[1]) for row in rows):
        pv = np.concatenate([row[2] for row in rows if row[:2] == (test, level)])
        kwta = np.concatenate([row[3] for row in rows if row[:2] == (test, level)])
        print(
            f"{test:<12}{level:>7.2f}{pv.mean():>10.1f}{(pv == 0).mean():>10.0%}"
            f"{kwta.mean():>11.1f}{(kwta == 0).mean():>12.0%}"
        )


def main() -> None:
    config = load_config(ROOT / "configs" / "laminar.yaml")
    rows = [row for seed in SEEDS for row in run_seed(config, seed)]
    print_table(rows)


if __name__ == "__main__":
    main()
