"""HALO Phase-2 task suite (issue #32).

Importing this package registers all built-in concrete tasks (importing
``random_noise`` triggers its ``@register_task`` decorator), so callers can
``build_task`` by name without importing concrete classes themselves.
"""

from __future__ import annotations

from halo.config.schema import TaskConfig
from halo.tasks.base import EncoderHint, Task, TaskInput, TaskLabel
from halo.tasks.context_switch import ContextSwitchTask

# Import concrete tasks for their registration side-effects.
from halo.tasks.random_noise import RandomNoiseTask
from halo.tasks.registry import (
    available_tasks,
    build_task,
    get_task_class,
    register_task,
)
from halo.tasks.sequence import SequenceTask

__all__ = [
    "ContextSwitchTask",
    "EncoderHint",
    "RandomNoiseTask",
    "SequenceTask",
    "Task",
    "TaskConfig",
    "TaskInput",
    "TaskLabel",
    "available_tasks",
    "build_task",
    "get_task_class",
    "register_task",
]
