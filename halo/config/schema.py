"""Pure-dataclass configuration hierarchy for HALO.

All parameters are captured here — no magic numbers elsewhere in the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ScalarEncoderConfig",
    "CategoryEncoderConfig",
    "HeterarchicalConfig",
    "CorticalConfig",
    "ThalamicConfig",
    "TRNConfig",
    "ReliabilityConfig",
    "ConsensusConfig",
    "HALOConfig",
    "TaskConfig",
]

_VALID_AGGREGATIONS = frozenset({"or", "weighted_sum"})
_VALID_CONSENSUS_METHODS = frozenset({"weighted_vote"})
_VALID_ENCODER_TYPES = frozenset({"scalar", "category"})


# ------------------------------------------------------------------
# Encoder configs
# ------------------------------------------------------------------

@dataclass
class ScalarEncoderConfig:
    """Parameters for :class:`~halo.encoders.ScalarEncoder`.

    References
    ----------
    Hawkins & Ahmad 2016, Fig. 1.
    NeoCortexAPI: Encoders/ScalarEncoder.cs.
    """

    n: int              # Total output bits; must match HALOConfig.n_input_dim
    w: int              # Active bits per encoding
    min_val: float      # Minimum of the input range
    max_val: float      # Maximum of the input range
    periodic: bool = False

    def __post_init__(self) -> None:
        if self.w < 1:
            raise ValueError(f"w must be ≥ 1, got {self.w}")
        if self.n <= self.w:
            raise ValueError(f"n must be > w, got n={self.n}, w={self.w}")
        if self.min_val >= self.max_val:
            raise ValueError(
                f"min_val must be < max_val, got {self.min_val} >= {self.max_val}"
            )


@dataclass
class CategoryEncoderConfig:
    """Parameters for :class:`~halo.encoders.CategoryEncoder`.

    References
    ----------
    NeoCortexAPI: Encoders/CategoryEncoder.cs.
    """

    n: int                              # Total output bits
    w: int                              # Active bits per category
    categories: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.w < 1:
            raise ValueError(f"w must be ≥ 1, got {self.w}")
        if not self.categories:
            raise ValueError("categories must be non-empty")
        if len(self.categories) != len(set(self.categories)):
            raise ValueError("categories must not contain duplicates")
        required = len(self.categories) * self.w
        if self.n < required:
            raise ValueError(
                f"n must be ≥ len(categories)*w = {required}, got n={self.n}"
            )


@dataclass
class HeterarchicalConfig:
    """Parameters for the HeterarchicalLayer lateral weight matrix.

    References
    ----------
    Apical dendrite modulation: Hawkins & Ahmad 2016.
    NAA lateral weights: NeoCortexAPI NAA/NeuralAssociationsAlgorithm.cs.
    """

    lateral_lr: float = 0.01        # Hebbian potentiation step for co-active column pairs
    lateral_decay: float = 0.001    # Decay for non-coactive synapses within potential pool
    lateral_sparsity: float = 0.1   # Fraction of column pairs connected (potential pool density)

    def __post_init__(self) -> None:
        if self.lateral_lr <= 0.0:
            raise ValueError(f"lateral_lr must be > 0, got {self.lateral_lr}")
        if self.lateral_decay < 0.0:
            raise ValueError(f"lateral_decay must be ≥ 0, got {self.lateral_decay}")
        if not (0.0 < self.lateral_sparsity <= 1.0):
            raise ValueError(
                f"lateral_sparsity must be in (0, 1], got {self.lateral_sparsity}"
            )


@dataclass
class CorticalConfig:
    """Parameters for each CorticalUnit (HTM Spatial Pooler + learning rules).

    References
    ----------
    Hawkins et al. 2011 — Hierarchical Temporal Memory white paper.
    NeoCortexAPI (Dobric): Entities/HtmConfig.cs.
    """

    # ------------------------------------------------------------------
    # Column topology
    # ------------------------------------------------------------------
    n_columns: int          # Total minicolumns, e.g. 2048
    sparsity: float         # Target fraction of active columns, e.g. 0.02

    # ------------------------------------------------------------------
    # Receptive field
    # ------------------------------------------------------------------
    potential_radius: int   # Input radius each column can connect to; -1 = global
    potential_pct: float    # Fraction of inputs in RF to sample as potential synapses

    # ------------------------------------------------------------------
    # Permanence (proximal synapses)
    # ------------------------------------------------------------------
    syn_perm_connected: float       # Threshold above which a synapse is "connected"
    syn_perm_active_inc: float      # Permanence increment when input is active
    syn_perm_inactive_dec: float    # Permanence decrement when input is inactive
    syn_perm_max: float             # Maximum permanence (HTM spec: 1.0)

    # ------------------------------------------------------------------
    # Inhibition
    # ------------------------------------------------------------------
    stimulus_threshold: float   # Min overlap score for a column to participate
    local_area_density: float   # Target fraction of active columns in inhibition area
    global_inhibition: bool     # True → global WTA; False → local neighbourhood WTA

    # ------------------------------------------------------------------
    # Homeostatic plasticity (boosting)
    # Schultz 1997; similar mechanism in NeoCortexAPI SpatialPooler.cs
    # ------------------------------------------------------------------
    max_boost: float                    # Maximum boost factor for underactive columns
    duty_cycle_period: int              # Steps over which duty cycles are averaged
    min_pct_overlap_duty_cycles: float  # Min overlap duty cycle fraction
    min_pct_active_duty_cycles: float   # Min active duty cycle fraction
    update_period: int                  # Steps between boost/inhibition radius updates

    # ------------------------------------------------------------------
    # Deprecated — used by placeholder Hebbian rule; removed in issue #14
    # ------------------------------------------------------------------
    learning_rate: float    # Legacy Hebbian delta magnitude

    # ------------------------------------------------------------------
    # Temporal Memory (distal synapses)
    # Hawkins et al. 2011 TM spec; NeoCortexAPI TemporalMemory.cs.
    # ------------------------------------------------------------------
    cells_per_column: int = 32
    activation_threshold: int = 13      # min connected synapses to prev active cells → active segment
    min_threshold: int = 10             # min potential synapses to prev active cells → matching segment
    max_new_synapse_count: int = 20     # max new synapses grown per winner cell per step
    initial_permanence: float = 0.21    # starting permanence for newly grown synapses
    permanence_increment: float = 0.1   # TM Hebbian increment
    permanence_decrement: float = 0.1   # TM Hebbian decrement
    predicted_segment_decrement: float = 0.0  # punishment decrement for wrong predictions

    # ------------------------------------------------------------------
    # Auto-derived (set in __post_init__, do NOT put in YAML)
    # ------------------------------------------------------------------
    syn_perm_trim_threshold: float = 0.0        # active_inc / 2
    syn_perm_below_stimulus_inc: float = 0.0    # connected / 10

    def __post_init__(self) -> None:
        # Topology
        if self.n_columns < 1:
            raise ValueError(f"n_columns must be ≥ 1, got {self.n_columns}")
        if not (0.0 < self.sparsity < 1.0):
            raise ValueError(f"sparsity must be in (0, 1), got {self.sparsity}")
        if self.potential_radius < -1:
            raise ValueError(
                f"potential_radius must be -1 (global) or ≥ 0, got {self.potential_radius}"
            )
        if not (0.0 < self.potential_pct <= 1.0):
            raise ValueError(
                f"potential_pct must be in (0, 1], got {self.potential_pct}"
            )

        # Permanence ordering
        if not (0.0 < self.syn_perm_connected < 1.0):
            raise ValueError(
                f"syn_perm_connected must be in (0, 1), got {self.syn_perm_connected}"
            )
        if self.syn_perm_active_inc <= 0.0:
            raise ValueError(
                f"syn_perm_active_inc must be > 0, got {self.syn_perm_active_inc}"
            )
        if self.syn_perm_inactive_dec <= 0.0:
            raise ValueError(
                f"syn_perm_inactive_dec must be > 0, got {self.syn_perm_inactive_dec}"
            )
        if self.syn_perm_inactive_dec >= self.syn_perm_active_inc:
            raise ValueError(
                "syn_perm_inactive_dec must be < syn_perm_active_inc "
                f"(got {self.syn_perm_inactive_dec} ≥ {self.syn_perm_active_inc})"
            )
        if self.syn_perm_max != 1.0:
            raise ValueError(
                f"syn_perm_max must be 1.0 per HTM spec, got {self.syn_perm_max}"
            )

        # Inhibition
        if self.stimulus_threshold < 0.0:
            raise ValueError(
                f"stimulus_threshold must be ≥ 0, got {self.stimulus_threshold}"
            )
        if not (0.0 < self.local_area_density < 1.0):
            raise ValueError(
                f"local_area_density must be in (0, 1), got {self.local_area_density}"
            )

        # Boosting
        if self.max_boost < 1.0:
            raise ValueError(f"max_boost must be ≥ 1.0, got {self.max_boost}")
        if self.duty_cycle_period < 1:
            raise ValueError(
                f"duty_cycle_period must be ≥ 1, got {self.duty_cycle_period}"
            )
        if self.update_period < 1:
            raise ValueError(f"update_period must be ≥ 1, got {self.update_period}")
        if not (0.0 < self.min_pct_overlap_duty_cycles < 1.0):
            raise ValueError(
                "min_pct_overlap_duty_cycles must be in (0, 1), "
                f"got {self.min_pct_overlap_duty_cycles}"
            )
        if not (0.0 < self.min_pct_active_duty_cycles < 1.0):
            raise ValueError(
                "min_pct_active_duty_cycles must be in (0, 1), "
                f"got {self.min_pct_active_duty_cycles}"
            )

        # Legacy
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")

        # Temporal Memory
        if self.cells_per_column < 1:
            raise ValueError(f"cells_per_column must be ≥ 1, got {self.cells_per_column}")
        if self.min_threshold <= 0:
            raise ValueError(f"min_threshold must be > 0, got {self.min_threshold}")
        if self.activation_threshold < self.min_threshold:
            raise ValueError(
                f"activation_threshold must be ≥ min_threshold "
                f"(got {self.activation_threshold} < {self.min_threshold})"
            )
        if self.max_new_synapse_count < 1:
            raise ValueError(
                f"max_new_synapse_count must be ≥ 1, got {self.max_new_synapse_count}"
            )
        if not (0.0 <= self.initial_permanence < self.syn_perm_connected):
            raise ValueError(
                f"initial_permanence must be in [0, syn_perm_connected), "
                f"got {self.initial_permanence} (syn_perm_connected={self.syn_perm_connected})"
            )
        if self.permanence_increment < 0.0:
            raise ValueError(
                f"permanence_increment must be ≥ 0, got {self.permanence_increment}"
            )
        if self.permanence_decrement < 0.0:
            raise ValueError(
                f"permanence_decrement must be ≥ 0, got {self.permanence_decrement}"
            )
        if self.predicted_segment_decrement < 0.0:
            raise ValueError(
                f"predicted_segment_decrement must be ≥ 0, "
                f"got {self.predicted_segment_decrement}"
            )

        # Auto-derive thresholds (NeoCortexAPI HtmConfig.cs pattern)
        self.syn_perm_trim_threshold = self.syn_perm_active_inc / 2.0
        self.syn_perm_below_stimulus_inc = self.syn_perm_connected / 10.0


@dataclass
class ThalamicConfig:
    """Parameters for the ThalamicLayer relay.

    Parameters
    ----------
    aggregation:
        ``"or"`` — bitwise union of all inputs (baseline, ignores reliability).
        ``"weighted_sum"`` — reliability-weighted accumulation with top-k
        thresholding to maintain a target output sparsity.
    output_sparsity:
        Fraction of output bits that should be active after ``"weighted_sum"``
        aggregation.  Ignored in ``"or"`` mode.  Must be in ``(0, 1)``.
        Defaults to ``0.02`` (2 %).
    """

    aggregation: str  # "or" | "weighted_sum"
    output_sparsity: float = 0.02  # target active fraction for weighted_sum

    def __post_init__(self) -> None:
        if self.aggregation not in _VALID_AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {_VALID_AGGREGATIONS}, "
                f"got {self.aggregation!r}"
            )
        if not (0.0 < self.output_sparsity < 1.0):
            raise ValueError(
                f"output_sparsity must be in (0, 1), got {self.output_sparsity}"
            )


@dataclass
class TRNConfig:
    """Parameters for the TRN gating layer.

    Thalamic Reticular Nucleus — selective inhibition based on entropy.
    Crick 1984; Pinault 2004.
    """

    entropy_threshold: float  # e.g. 0.5 — gate when entropy exceeds this

    def __post_init__(self) -> None:
        if not (0.0 <= self.entropy_threshold <= 1.0):
            raise ValueError(
                f"entropy_threshold must be in [0, 1], got {self.entropy_threshold}"
            )


@dataclass
class ReliabilityConfig:
    """Parameters for the ReliabilityModule.

    Dopamine-modulated plasticity: Schultz 1997.
    """

    initial_score: float  # e.g. 0.5
    alpha: float          # EMA decay, e.g. 0.1
    min_score: float      # e.g. 0.01
    max_score: float      # e.g. 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_score <= self.initial_score <= self.max_score <= 1.0):
            raise ValueError(
                "Must satisfy 0 ≤ min_score ≤ initial_score ≤ max_score ≤ 1; "
                f"got min={self.min_score}, init={self.initial_score}, "
                f"max={self.max_score}"
            )
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")


@dataclass
class ConsensusConfig:
    """Parameters for the ConsensusEngine."""

    method: str  # "weighted_vote"

    def __post_init__(self) -> None:
        if self.method not in _VALID_CONSENSUS_METHODS:
            raise ValueError(
                f"method must be one of {_VALID_CONSENSUS_METHODS}, "
                f"got {self.method!r}"
            )


_VALID_TASK_ENCODER_HINTS = {"scalar", "category", "raw"}


@dataclass
class TaskConfig:
    """Selects and parameterises a concrete :class:`~halo.tasks.Task` (issue #32).

    One generic config (``type`` + ``params``) rather than a per-task union, so
    adding a task means registering a class in ``halo/tasks/`` with no edit to
    this file.  Task-specific parameters are validated by the task itself.

    Parameters
    ----------
    type:
        Registry key of the concrete task, e.g. ``"sequence"``.
    n_input_dim:
        Input width the task produces; must match ``HALOConfig.n_input_dim``.
    encoder_hint:
        Optional.  If given, must match the task's own ``encoder_hint``
        (``"scalar"``, ``"category"`` or ``"raw"``); checked in ``build_task``.
    seed:
        Seed passed to ``Task.reset`` for a reproducible stream.
    params:
        Task-specific keyword arguments.
    """

    type: str
    n_input_dim: int
    encoder_hint: str | None = None
    seed: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.type:
            raise ValueError("task.type must be a non-empty registry key")
        if self.n_input_dim < 1:
            raise ValueError(f"task.n_input_dim must be ≥ 1, got {self.n_input_dim}")
        if self.encoder_hint is not None and self.encoder_hint not in _VALID_TASK_ENCODER_HINTS:
            raise ValueError(
                f"task.encoder_hint must be one of {sorted(_VALID_TASK_ENCODER_HINTS)}, "
                f"got {self.encoder_hint!r}"
            )


@dataclass
class HALOConfig:
    """Top-level configuration for the full HALO pipeline."""

    n_units: int
    n_input_dim: int
    cortical: CorticalConfig
    thalamic: ThalamicConfig
    trn: TRNConfig
    reliability: ReliabilityConfig
    consensus: ConsensusConfig
    max_steps: int
    seed: int
    encoder: ScalarEncoderConfig | CategoryEncoderConfig | None = None
    heterarchical: HeterarchicalConfig = field(default_factory=HeterarchicalConfig)
    task: TaskConfig | None = None

    def __post_init__(self) -> None:
        if self.n_units < 1:
            raise ValueError(f"n_units must be ≥ 1, got {self.n_units}")
        if self.n_input_dim < 1:
            raise ValueError(f"n_input_dim must be ≥ 1, got {self.n_input_dim}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be ≥ 1, got {self.max_steps}")
        if self.encoder is not None and self.encoder.n != self.n_input_dim:
            raise ValueError(
                f"encoder.n must equal n_input_dim "
                f"(got encoder.n={self.encoder.n}, n_input_dim={self.n_input_dim})"
            )
        if self.task is not None and self.task.n_input_dim != self.n_input_dim:
            raise ValueError(
                f"task.n_input_dim must equal n_input_dim "
                f"(got task.n_input_dim={self.task.n_input_dim}, n_input_dim={self.n_input_dim})"
            )
