"""The YAML loader picks the right concrete Task (issue #32 acceptance)."""

from __future__ import annotations

from pathlib import Path

import yaml

import halo.tasks  # noqa: F401  (registers the built-in tasks)
from halo.config.loader import load_config
from halo.tasks.registry import build_task
from halo.tasks.sequence import SequenceTask

_BASELINE = Path(__file__).resolve().parents[2] / "configs" / "baseline.yaml"


def test_loader_builds_task_from_yaml(tmp_path: Path) -> None:
    raw = yaml.safe_load(_BASELINE.read_text(encoding="utf-8"))
    raw["task"] = {
        "type": "sequence",
        "n_input_dim": raw["n_input_dim"],
        "seed": 3,
        "params": {"alphabet": 4, "w": 8},
    }
    path = tmp_path / "with_task.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(path)
    assert cfg.task is not None
    task = build_task(cfg.task)
    assert isinstance(task, SequenceTask)
    assert task.w == 8


def test_config_without_task_section_still_loads() -> None:
    assert load_config(_BASELINE).task is None
