"""Rolling-press micro-batch gradient accumulation with clipping, decay, and epoch isolation."""

from .api import (
    RollPressAccumulatorBank,
    accumulate_micro_states,
    compute_grad_step_from_totals,
)
from .types import (
    RollPressEpochSlot,
    RollPressGradStep,
)

__all__ = [
    "RollPressAccumulatorBank",
    "RollPressEpochSlot",
    "RollPressGradStep",
    "accumulate_micro_states",
    "compute_grad_step_from_totals",
]
