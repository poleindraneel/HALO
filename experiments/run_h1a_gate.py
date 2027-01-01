"""H1a gate: PV divisive inhibition against k-WTA on the same drive (issue #54).

Learning and boosting stay off: only _compute_drive() is used, never encode() or learn().

Usage
-----
    python experiments/run_h1a_gate.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import csv

sys.path.insert(0, str(Path(__file__).parent.parent))

from halo.config.loader import load_config
from halo.config.schema import HALOConfig, ScalarEncoderConfig
from halo.encoders.scalar import ScalarEncoder
from halo.models.cortical_unit import CorticalUnit
from halo.models.inhibition import calibrate_pv, pv_inhibition
from halo.models.l4 import l4_relay

ROOT = Path(__file__).parent.parent
SEEDS = range(10)
GAINS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
BACKGROUNDS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
THETA_SCALES = (0.9, 1.1)
NOISE_BITS = (1, 5, 10, 21, 40)
INPUT_SIZES = ((512, 42), (1024, 84))  # (input bits, active bits), same density as 256 and 21
PV_STRENGTHS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # times the configured pv_lambda

# One result: (test name, level, PV sizes per input, k-WTA sizes per input)
Row = tuple[str, float, np.ndarray, np.ndarray]


def encode_values(config: HALOConfig, values: np.ndarray) -> np.ndarray:
    """Encode scalar values with the encoder from the config."""
    enc = config.encoder
    assert isinstance(enc, ScalarEncoderConfig)
    encoder = ScalarEncoder(n=enc.n, w=enc.w, min_val=enc.min_val, max_val=enc.max_val)
    return np.array([encoder.encode(value).bits for value in values])


def compute_drives(unit: CorticalUnit, inputs: np.ndarray) -> np.ndarray:
    return np.array([unit._compute_drive(x)[0] for x in inputs])


def noise_inputs(rng: np.random.Generator, n_active: int, input_dim: int) -> np.ndarray:
    """Return 50 binary inputs, each with *n_active* bits at random positions."""
    inputs = np.zeros((50, input_dim))
    for row in inputs:
        row[rng.choice(input_dim, size=n_active, replace=False)] = 1.0
    return inputs


def measure(
    unit: CorticalUnit, drives: np.ndarray, theta_scale: float = 1.0, strength: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Apply both rules to the same drives and count the active columns."""
    assert unit._pv_epsilon is not None and unit._pv_theta is not None
    pv = [
        pv_inhibition(
            drive,
            epsilon=unit._pv_epsilon,
            theta=unit._pv_theta * theta_scale,
            pv_lambda=unit._laminar.pv_lambda * strength,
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
    reference = encode_values(config, np.linspace(0.0, 0.45, 50))
    unit.calibrate_inhibition(reference)
    drives = compute_drives(unit, encode_values(config, np.linspace(0.55, 1.0, 50)))

    rows: list[Row] = []
    for gain in GAINS:
        rows.append(("gain", gain, *measure(unit, l4_relay(drives, gain=gain))))
    for background in BACKGROUNDS:
        rows.append(
            ("background", background, *measure(unit, l4_relay(drives, background=background)))
        )
    for scale in THETA_SCALES:
        for gain in GAINS:
            sizes = measure(unit, l4_relay(drives, gain=gain), theta_scale=scale)
            rows.append((f"gain, theta x{scale}", gain, *sizes))
    rng = np.random.default_rng(1000 + seed)
    for n_active in NOISE_BITS:
        noise = noise_inputs(rng, n_active, config.n_input_dim)
        rows.append(("noise bits", n_active, *measure(unit, compute_drives(unit, noise))))
    for strength in PV_STRENGTHS:
        rows.append(("PV strength", strength, *measure(unit, drives, strength=strength)))
    # Control without PV: A fixed threshold on the drive, matched to k in the same way.
    # With Lambda = 0 ,r>theta is the same as drive>epsilon*theta
    epsilon, theta = calibrate_pv(
        compute_drives(unit, reference),
        unit._k,
        epsilon_ratio=config.laminar.pv_epsilon_ratio,
        pv_lambda=0.0,
    )
    for gain in GAINS:
        drive = l4_relay(drives, gain=gain)
        active = (drive > epsilon * theta).sum(axis=1)
        rows.append(("gain, PV off", gain, active, measure(unit, drive)[1]))
    for background in BACKGROUNDS:
        drive = l4_relay(drives, background=background)
        active = (drive > epsilon * theta).sum(axis=1)
        rows.append(("background, PV off", background, active, measure(unit, drive)[1]))
    return rows


def print_table(rows: list[Row]) -> None:
    """Print PV size (mean, lowest and highest seed) and the share of empty assemblies."""
    print(
        f"{'test':<18}{'level':>6}{'PV':>8}{'min':>7}{'max':>7}{'empty':>7}{'kWTA':>7}{'empty':>7}"
    )
    for test, level in dict.fromkeys((row[0], row[1]) for row in rows):
        group = [row for row in rows if row[:2] == (test, level)]
        seeds = np.array([row[2].mean() for row in group])  # one mean size per seed
        pv = np.concatenate([row[2] for row in group])
        kwta = np.concatenate([row[3] for row in group])
        print(
            f"{test:<18}{level:>6.2f}{seeds.mean():>8.1f}{seeds.min():>7.1f}{seeds.max():>7.1f}"
            f"{(pv == 0).mean():>7.0%}{kwta.mean():>7.1f}{(kwta == 0).mean():>7.0%}"
        )


def save_csv(results: dict[int, list[Row]], path: Path) -> None:
    """Save one line per seed, test and level."""
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["seed", "test", "level", "pv_size", "pv_empty", "kwta_size", "kwta_empty"])
        for seed, rows in results.items():
            for test, level, pv, kwta in rows:
                sizes = [pv.mean(), (pv == 0).mean(), kwta.mean(), (kwta == 0).mean()]
                writer.writerow([seed, test, level, *sizes])


def main() -> None:
    config = load_config(ROOT / "configs" / "laminar.yaml")
    assert isinstance(config.encoder, ScalarEncoderConfig)

    results = {seed: run_seed(config, seed) for seed in SEEDS}
    for n_inputs, n_active in INPUT_SIZES:
        encoder = replace(config.encoder, n=n_inputs, w=n_active)
        larger = replace(config, n_input_dim=n_inputs, encoder=encoder)
        for seed in SEEDS:
            for test, level, pv, kwta in run_seed(larger, seed):
                if test == "gain":
                    results[seed].append((f"gain, {n_inputs} bits", level, pv, kwta))
    print_table([row for rows in results.values() for row in rows])
    save_csv(results, ROOT / "experiments" / "results" / "h1a_gate.csv")


if __name__ == "__main__":
    main()
