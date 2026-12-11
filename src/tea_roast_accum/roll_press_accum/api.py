from __future__ import annotations

import math
from typing import Iterable

from tea_roast_accum.drum_batch_merge.types import MICRO_SCALE, MergedDrumState
from tea_roast_accum.tea_epoch_ledger.types import RuleEpochConfig

from .types import RollPressEpochSlot, RollPressGradStep


def compute_grad_step_from_totals(
    rule_epoch: int,
    macro_step: int,
    active_samples: int,
    grad_ox_micro: int,
    grad_press_micro: int,
    epoch_config: RuleEpochConfig,
) -> RollPressGradStep:
    """Project accumulated integer micro-unit gradients with L2 clipping and decay."""
    if active_samples <= 0:
        decay = float(epoch_config.decay_rate) ** max(0, int(macro_step))
        return RollPressGradStep(
            rule_epoch=int(rule_epoch),
            macro_step=int(macro_step),
            active_samples=0,
            raw_grad_ox=0.0,
            raw_grad_press=0.0,
            mean_grad_ox=0.0,
            mean_grad_press=0.0,
            clipped_grad_ox=0.0,
            clipped_grad_press=0.0,
            decayed_grad_ox=0.0,
            decayed_grad_press=0.0,
            raw_norm=0.0,
            clipped_norm=0.0,
            was_clipped=False,
            decay_factor=decay,
        )

    raw_ox = grad_ox_micro / MICRO_SCALE
    raw_pr = grad_press_micro / MICRO_SCALE
    mean_ox = grad_ox_micro / (active_samples * MICRO_SCALE)
    mean_pr = grad_press_micro / (active_samples * MICRO_SCALE)
    raw_norm = math.hypot(mean_ox, mean_pr)

    clip_limit = max(1e-12, float(epoch_config.grad_clip_norm))
    if raw_norm > clip_limit:
        scale = clip_limit / raw_norm
        c_ox = mean_ox * scale
        c_pr = mean_pr * scale
        c_norm = math.hypot(c_ox, c_pr)
        was_clipped = True
    else:
        c_ox = mean_ox
        c_pr = mean_pr
        c_norm = raw_norm
        was_clipped = False

    decay_factor = float(epoch_config.decay_rate) ** max(0, int(macro_step))
    return RollPressGradStep(
        rule_epoch=int(rule_epoch),
        macro_step=int(macro_step),
        active_samples=int(active_samples),
        raw_grad_ox=raw_ox,
        raw_grad_press=raw_pr,
        mean_grad_ox=mean_ox,
        mean_grad_press=mean_pr,
        clipped_grad_ox=c_ox,
        clipped_grad_press=c_pr,
        decayed_grad_ox=c_ox * decay_factor,
        decayed_grad_press=c_pr * decay_factor,
        raw_norm=raw_norm,
        clipped_norm=c_norm,
        was_clipped=was_clipped,
        decay_factor=decay_factor,
    )


def accumulate_micro_states(
    micro_states: Iterable[MergedDrumState],
    epoch_config: RuleEpochConfig,
    macro_step: int = 0,
) -> RollPressGradStep:
    """Accumulate gradients across micro-batches with exact batch-size invariance."""
    total_active = 0
    ox_micro = 0
    pr_micro = 0
    for state in micro_states:
        if state.rule_epoch != epoch_config.rule_epoch:
            raise ValueError(
                f"Epoch isolation violation: state epoch {state.rule_epoch} != active {epoch_config.rule_epoch}"
            )
        for bucket in state.drum_buckets.values():
            total_active += bucket.active_count
            ox_micro += bucket.grad_ox_sum_micro
            pr_micro += bucket.grad_press_sum_micro

    return compute_grad_step_from_totals(
        rule_epoch=epoch_config.rule_epoch,
        macro_step=macro_step,
        active_samples=total_active,
        grad_ox_micro=ox_micro,
        grad_press_micro=pr_micro,
        epoch_config=epoch_config,
    )


class RollPressAccumulatorBank:
    """Epoch-isolated stateful accumulator bank preventing cross-epoch gradient leakage."""

    def __init__(self, initial_epoch: int = 1) -> None:
        self._active_epoch: int = int(initial_epoch)
        self._slots: dict[int, RollPressEpochSlot] = {
            self._active_epoch: RollPressEpochSlot(rule_epoch=self._active_epoch)
        }

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    def get_slot(self, rule_epoch: int) -> RollPressEpochSlot:
        epoch = int(rule_epoch)
        if epoch not in self._slots:
            self._slots[epoch] = RollPressEpochSlot(
                rule_epoch=epoch,
                isolated=(epoch != self._active_epoch),
            )
        return self._slots[epoch]

    def activate_epoch(self, new_epoch: int) -> list[int]:
        """Switch active epoch and isolate all other epoch accumulator slots."""
        target = int(new_epoch)
        self._active_epoch = target
        isolated_ids: list[int] = []
        for ep, slot in list(self._slots.items()):
            if ep != target:
                self._slots[ep] = RollPressEpochSlot(
                    rule_epoch=slot.rule_epoch,
                    active_samples=slot.active_samples,
                    grad_ox_micro=slot.grad_ox_micro,
                    grad_press_micro=slot.grad_press_micro,
                    macro_steps_completed=slot.macro_steps_completed,
                    isolated=True,
                    last_step=slot.last_step,
                )
                isolated_ids.append(ep)
        if target in self._slots:
            cur = self._slots[target]
            self._slots[target] = RollPressEpochSlot(
                rule_epoch=target,
                active_samples=cur.active_samples,
                grad_ox_micro=cur.grad_ox_micro,
                grad_press_micro=cur.grad_press_micro,
                macro_steps_completed=cur.macro_steps_completed,
                isolated=False,
                last_step=cur.last_step,
            )
        else:
            self._slots[target] = RollPressEpochSlot(rule_epoch=target, isolated=False)
        return sorted(isolated_ids)

    def reset_epoch(self, rule_epoch: int) -> None:
        epoch = int(rule_epoch)
        self._slots[epoch] = RollPressEpochSlot(
            rule_epoch=epoch,
            isolated=(epoch != self._active_epoch),
        )

    def ingest_merged_state(
        self,
        state: MergedDrumState,
        epoch_config: RuleEpochConfig,
        finalize_step: bool = True,
    ) -> RollPressGradStep:
        """Accumulate a merged batch into the active epoch slot only."""
        if state.rule_epoch != self._active_epoch or epoch_config.rule_epoch != self._active_epoch:
            raise ValueError(
                f"Cannot accumulate epoch {state.rule_epoch} into active epoch {self._active_epoch}"
            )
        slot = self.get_slot(self._active_epoch)
        add_active = state.total_active
        add_ox = sum(b.grad_ox_sum_micro for b in state.drum_buckets.values())
        add_pr = sum(b.grad_press_sum_micro for b in state.drum_buckets.values())

        new_active = slot.active_samples + add_active
        new_ox = slot.grad_ox_micro + add_ox
        new_pr = slot.grad_press_micro + add_pr
        step_idx = slot.macro_steps_completed
        step = compute_grad_step_from_totals(
            rule_epoch=self._active_epoch,
            macro_step=step_idx,
            active_samples=new_active,
            grad_ox_micro=new_ox,
            grad_press_micro=new_pr,
            epoch_config=epoch_config,
        )
        next_steps = step_idx + 1 if finalize_step else step_idx
        self._slots[self._active_epoch] = RollPressEpochSlot(
            rule_epoch=self._active_epoch,
            active_samples=new_active,
            grad_ox_micro=new_ox,
            grad_press_micro=new_pr,
            macro_steps_completed=next_steps,
            isolated=False,
            last_step=step,
        )
        return step

    def snapshot_all_slots(self) -> dict[int, dict[str, object]]:
        return {ep: self._slots[ep].to_dict() for ep in sorted(self._slots)}
