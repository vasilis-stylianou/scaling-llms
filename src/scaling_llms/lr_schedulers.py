import math
from enum import StrEnum
from typing import Callable

import torch


# -----------------------------
# LR SCHEDULE TYPES
# -----------------------------
class LRSchedule(StrEnum):
    NONE = "none"
    LINEAR = "linear"
    COSINE = "cosine"
    TRAPEZOIDAL = "trapezoidal"


def parse_lr_schedule(lr_schedule: str | None) -> LRSchedule:
    """Parse a schedule name; None means "none" (constant LR)."""
    if lr_schedule is None:
        return LRSchedule.NONE
    try:
        return LRSchedule(lr_schedule)
    except ValueError as e:
        allowed = [s.value for s in LRSchedule]
        raise ValueError(
            f"Unsupported lr_schedule: {lr_schedule}; must be one of {allowed}"
        ) from e


# -----------------------------
# HELPERS
# -----------------------------
def _validate_common(num_steps: int, warmup_steps: int, min_lr_ratio: float) -> None:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0; got {num_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
    if warmup_steps > num_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) must be <= num_steps ({num_steps})"
        )
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1]; got {min_lr_ratio}")


def _warmup_multiplier(step: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    return 1.0


def _decay_progress_after_warmup(step: int, warmup_steps: int, num_steps: int) -> float:
    denom = max(1, num_steps - warmup_steps)
    progress = float(step - warmup_steps + 1) / float(denom)
    return min(max(progress, 0.0), 1.0)


# -----------------------------
# LR LAMBDA FACTORIES
# -----------------------------
# Each returns lr_lambda(step) -> multiplier on the base LR for optimization
# step `step` (0-based).
def make_constant_lr_lambda() -> Callable[[int], float]:
    """Constant multiplier of 1.0 (the "none" schedule)."""

    def lr_lambda(step: int) -> float:
        return 1.0

    return lr_lambda


def make_linear_lr_lambda(
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
) -> Callable[[int], float]:
    """
    Linear LR multiplier.

    Phases:
        1. Warmup: linearly increases to 1.0 over warmup_steps.
        2. Decay: linearly decreases to min_lr_ratio over the remaining steps.
    """
    _validate_common(num_steps, warmup_steps, min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return _warmup_multiplier(step, warmup_steps)
        progress = _decay_progress_after_warmup(step, warmup_steps, num_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)

    return lr_lambda


def make_cosine_lr_lambda(
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
) -> Callable[[int], float]:
    """
    Cosine LR multiplier.

    Phases:
        1. Warmup: linearly increases to 1.0 over warmup_steps.
        2. Decay: cosine decays to min_lr_ratio over the remaining steps.
    """
    _validate_common(num_steps, warmup_steps, min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return _warmup_multiplier(step, warmup_steps)
        progress = _decay_progress_after_warmup(step, warmup_steps, num_steps)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
            1.0 + math.cos(math.pi * progress)
        )

    return lr_lambda


def make_trapezoidal_lr_lambda(
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
    decay_steps: int | None = None,
) -> Callable[[int], float]:
    """
    Trapezoidal (warmup-stable-decay) LR multiplier.

    Phases:
        1. Warmup: linearly increases to 1.0 over warmup_steps.
        2. Stable: stays at 1.0 until the decay phase starts.
        3. Decay: linearly decreases to min_lr_ratio over decay_steps.
    """
    _validate_common(num_steps, warmup_steps, min_lr_ratio)

    if decay_steps is None:
        raise ValueError("decay_steps must be set for trapezoidal schedule")

    decay_steps = int(decay_steps)
    if not (0 < decay_steps <= num_steps):
        raise ValueError(
            f"decay_steps must be in (0, num_steps] for trapezoidal; got {decay_steps}"
        )

    if warmup_steps + decay_steps > num_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) "
            f"exceeds num_steps ({num_steps})"
        )
    decay_start_step = num_steps - decay_steps

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return _warmup_multiplier(step, warmup_steps)

        if step < decay_start_step:
            return 1.0

        progress = float(step - decay_start_step + 1) / float(max(1, decay_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)

    return lr_lambda


def make_lr_lambda(
    lr_schedule: str | None,
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
    decay_steps: int | None = None,
) -> Callable[[int], float]:
    """LR multiplier for optimization step `step`, as a pure function of the step."""
    schedule = parse_lr_schedule(lr_schedule)
    if schedule == LRSchedule.NONE:
        return make_constant_lr_lambda()

    common_kwargs = dict(
        warmup_steps=int(warmup_steps),
        num_steps=int(num_steps),
        min_lr_ratio=float(min_lr_ratio),
    )
    if schedule == LRSchedule.LINEAR:
        return make_linear_lr_lambda(**common_kwargs)
    if schedule == LRSchedule.COSINE:
        return make_cosine_lr_lambda(**common_kwargs)
    if schedule == LRSchedule.TRAPEZOIDAL:
        return make_trapezoidal_lr_lambda(**common_kwargs, decay_steps=decay_steps)
    raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")


# -----------------------------
# PHASE BOUNDARIES
# -----------------------------
def lr_phase_ends(
    lr_schedule: str | None,
    num_steps: int,
    warmup_steps: int = 0,
    decay_steps: int | None = None,
) -> dict[str, int]:
    """
    Last optimization step (0-based) of each non-empty LR phase, by name:

      "warmup_end": last warmup step (any schedule with warmup_steps > 0)
      "stable_end": last step at peak LR before the decay starts (trapezoidal)

    A checkpoint saved after step `s` resumes at `s + 1`, so the "stable_end"
    checkpoint resumes exactly at the first decay step. The final phase ends at
    the last training step, which latest.pt already covers, so it is not listed.
    """
    schedule = parse_lr_schedule(lr_schedule)
    ends: dict[str, int] = {}
    if schedule == LRSchedule.NONE:
        return ends

    warmup_steps = int(warmup_steps)
    if warmup_steps > 0:
        ends["warmup_end"] = warmup_steps - 1

    if schedule == LRSchedule.TRAPEZOIDAL and decay_steps is not None:
        decay_start_step = int(num_steps) - int(decay_steps)
        if decay_start_step > warmup_steps:  # the stable phase has at least one step
            ends["stable_end"] = decay_start_step - 1

    return ends


# -----------------------------
# STEP-INDEXED LR SCHEDULE
# -----------------------------
class StepLRSchedule:
    """
    LR as a pure function of the optimization step: lr_g(k) = base_lr_g * lr_lambda(k).

    Call apply(k) right before optimizer step k. Nothing here needs to be
    checkpointed: the trainer's step_idx is the only counter, so a resumed run
    gets the right LR from its restored step_idx and the current config.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, lr_lambda: Callable[[int], float]):
        self.optimizer = optimizer
        self.lr_lambda = lr_lambda
        # Per-group base LRs (muP gives hidden weights a different base LR).
        # Must be captured from the freshly built optimizer (i.e. from the config),
        # never after a checkpoint load or after anything has scaled the LR.
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    def multiplier(self, step_idx: int) -> float:
        return float(self.lr_lambda(step_idx))

    def apply(self, step_idx: int) -> None:
        """Set every param group's LR for optimizer step `step_idx`."""
        mult = self.multiplier(step_idx)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * mult


# -----------------------------
# MAIN FACTORY FUNCTION
# -----------------------------
def make_lr_schedule(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str | None,
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
    decay_steps: int | None = None,
) -> StepLRSchedule:
    """
    Build the step-indexed LR schedule. Create it right after the optimizer so the
    base LRs are the configured ones.
    """
    lr_lambda = make_lr_lambda(
        lr_schedule,
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        decay_steps=decay_steps,
    )
    return StepLRSchedule(optimizer, lr_lambda)
