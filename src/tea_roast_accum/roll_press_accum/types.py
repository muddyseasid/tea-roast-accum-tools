from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RollPressGradStep:
    """Finalized gradient update vector after micro-batch merge, clipping, and decay."""

    rule_epoch: int
    macro_step: int
    active_samples: int
    raw_grad_ox: float
    raw_grad_press: float
    mean_grad_ox: float
    mean_grad_press: float
    clipped_grad_ox: float
    clipped_grad_press: float
    decayed_grad_ox: float
    decayed_grad_press: float
    raw_norm: float
    clipped_norm: float
    was_clipped: bool
    decay_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "macro_step": self.macro_step,
            "active_samples": self.active_samples,
            "raw_grad_ox": self.raw_grad_ox,
            "raw_grad_press": self.raw_grad_press,
            "mean_grad_ox": self.mean_grad_ox,
            "mean_grad_press": self.mean_grad_press,
            "clipped_grad_ox": self.clipped_grad_ox,
            "clipped_grad_press": self.clipped_grad_press,
            "decayed_grad_ox": self.decayed_grad_ox,
            "decayed_grad_press": self.decayed_grad_press,
            "raw_norm": self.raw_norm,
            "clipped_norm": self.clipped_norm,
            "was_clipped": self.was_clipped,
            "decay_factor": self.decay_factor,
        }


@dataclass(frozen=True)
class RollPressEpochSlot:
    """Fixed-size micro-unit gradient accumulator isolated to a single rule_epoch."""

    rule_epoch: int
    active_samples: int = 0
    grad_ox_micro: int = 0
    grad_press_micro: int = 0
    macro_steps_completed: int = 0
    isolated: bool = False
    last_step: RollPressGradStep | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "active_samples": self.active_samples,
            "grad_ox_micro": self.grad_ox_micro,
            "grad_press_micro": self.grad_press_micro,
            "macro_steps_completed": self.macro_steps_completed,
            "isolated": self.isolated,
            "last_step": None if self.last_step is None else self.last_step.to_dict(),
        }
