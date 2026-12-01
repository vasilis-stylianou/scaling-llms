import math
from enum import StrEnum
from typing import Callable

from torch.optim.lr_scheduler import LambdaLR


# -----------------------------
# LR SCHEDULE TYPES
# -----------------------------
class LRSchedule(StrEnum):
    NONE = "none"
    LINEAR = "linear"
    COSINE = "cosine"
    TRAPEZOIDAL = "trapezoidal"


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
def make_linear_lr_lambda(
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
) -> Callable[[int], float]:
    """
    Create a LambdaLR-compatible linear LR multiplier.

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
    Create a LambdaLR-compatible cosine LR multiplier.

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
    Create a LambdaLR-compatible trapezoidal LR multiplier.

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


# -----------------------------
# MAIN FACTORY FUNCTION
# -----------------------------
def make_lr_scheduler(
    optimizer,
    lr_schedule: str | None,
    num_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
    decay_steps: int | None = None,
) -> LambdaLR | None:
    if lr_schedule is None:
        return None

    try:
        lr_schedule = LRSchedule(lr_schedule)
    except ValueError as e:
        allowed = [s.value for s in LRSchedule]
        raise ValueError(
            f"Unsupported lr_schedule: {lr_schedule}; must be one of {allowed}"
        ) from e

    if lr_schedule == LRSchedule.NONE:
        return None

    common_kwargs = dict(
        warmup_steps=int(warmup_steps),
        num_steps=int(num_steps),
        min_lr_ratio=float(min_lr_ratio),
    )
    if lr_schedule == LRSchedule.LINEAR:
        lr_lambda = make_linear_lr_lambda(**common_kwargs)
    elif lr_schedule == LRSchedule.COSINE:
        lr_lambda = make_cosine_lr_lambda(**common_kwargs)
    elif lr_schedule == LRSchedule.TRAPEZOIDAL:
        lr_lambda = make_trapezoidal_lr_lambda(
            **common_kwargs,
            decay_steps=decay_steps,
        )
    else:
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")

    return LambdaLR(optimizer, lr_lambda)
