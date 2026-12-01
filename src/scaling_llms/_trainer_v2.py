from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Any, Literal
import torch

from scaling_llms.checkpointing import get_model_class_info, CheckpointManager
from scaling_llms.constants import CKPT_FILES, METADATA_FILES, METRIC_CATS
from scaling_llms.distributed import (
    apply_all_reduce_if_distributed,
    is_distributed,
    get_local_rank,
    get_world_size,
    is_ddp_model,
    is_main_process,
)
from scaling_llms.tracking import Run
from scaling_llms.utils.config import BaseJsonConfig
from scaling_llms.lr_schedulers import LRSchedule
from scaling_llms.utils.training import (
    compute_grad_zero_frac,
    compute_grad_norm,
    compute_param_norm,
    compute_grad_to_param_ratio,
    make_autocast_context,
    make_train_iterator,
    make_trainer_logger,
    make_timer,
)


# =============================================================================
# TRAINER CONFIG
# -----------------------------------------------------------------------------
# Declarative, user-facing config + validation ONLY. Device resolution has been
# moved to RuntimeContext (see below), so this class no longer mutates itself in
# __post_init__ beyond validation. The device/precision/fused_adamw/use_compile
# fields here are the *requested* values; the *resolved* values live on
# RuntimeContext.
# =============================================================================
@dataclass
class OptimizationConfig(BaseJsonConfig):
    num_steps: int
    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    weight_decay_base_depth: int | None = None  # if set, scale wd by (base_depth / n_layer)**2
    precision: str = "bf16"  # requested; resolved on RuntimeContext
    grad_clip_norm: float | None = 1.0
    device: str = "auto"  # requested device: "auto" | "cpu" | "cuda"
    fused_adamw: bool | None = None  # None = auto: True on CUDA, False on CPU

    # Derived Args
    accum_steps: int = field(init=False, default=1)
    ## accum_steps is derived at runtime from
    ## DataLoaderConfig.train_global_batch_size + train_batch_size + world_size.
    ## Kept on TrainerConfig so Trainer can read self.cfg.accum_steps at train time.

    @classmethod
    def _postprocess_loaded_data(cls, data: dict[str, Any]) -> dict[str, Any]:
        # Legacy migration: accum_steps used to be user-set; it is now derived at
        # runtime from DataLoaderConfig.train_global_batch_size + world_size.
        data.pop("accum_steps", None)
        return data


@dataclass
class LRSchedulerConfig(BaseJsonConfig):
    lr_schedule: str | None = None  # "none", "cosine", "linear", "trapezoidal"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0
    decay_steps: int | None = None  # only used for "trapezoidal"

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be > 0; got {self.num_steps}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0; got {self.lr}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0; got {self.weight_decay}")
        if (
            self.weight_decay_base_depth is not None
            and self.weight_decay_base_depth <= 0
        ):
            raise ValueError(
                "weight_decay_base_depth must be > 0 when set; "
                f"got {self.weight_decay_base_depth}"
            )

        try:
            LRSchedule(self.lr_schedule)
        except ValueError as e:
            allowed = [s.value for s in LRSchedule]
            raise ValueError(
                f"Unsupported lr_schedule: {self.lr_schedule}; must be one of {allowed}"
            ) from e

        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0; got {self.warmup_steps}")
        if self.warmup_steps > self.num_steps:
            raise ValueError(
                f"warmup_steps must be <= num_steps (={self.num_steps}); got {self.warmup_steps}"
            )

        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0,1]; got {self.min_lr_ratio}")

        if self.lr_schedule == LRSchedule.TRAPEZOIDAL:
            if self.decay_steps is None:
                raise ValueError("decay_steps must be set for trapezoidal schedule")

            decay_steps = int(self.decay_steps)
            if not (0 < decay_steps <= self.num_steps):
                raise ValueError(
                    f"decay_steps must be in (0, num_steps] for trapezoidal; got {decay_steps}"
                )
            if self.warmup_steps + decay_steps > self.num_steps:
                raise ValueError(
                    f"warmup_steps ({self.warmup_steps}) + decay_steps ({decay_steps}) "
                    f"exceeds num_steps ({self.num_steps})"
                )

        # If schedule is none, min_lr_ratio doesn't matter.
        if self.lr_schedule == LRSchedule.NONE:
            self.min_lr_ratio = 1.0

        # Default to saving a checkpoint at the end of stable LR for trapezoidal schedule
        if self.ckpt_at_stable_end is None:
            self.ckpt_at_stable_end = self.lr_schedule == LRSchedule.TRAPEZOIDAL

    @property
    def decay_start_step(self) -> int | None:
        if self.lr_schedule != LRSchedule.TRAPEZOIDAL or self.decay_steps is None:
            return None
        return self.num_steps - int(self.decay_steps)
    

@dataclass
class LoggingConfig(BaseJsonConfig):
    enable_tb: bool = False
    net_freq: int = -1
    sys_freq: int = -1
    eval_freq: int = -1
    ckpt_freq: int = -1
    keep_last_n: int | None = 3
    best_eval_nll_tol: float = 1e-4
    ckpt_at_stable_end: bool | None = None  # if True, also save a checkpoint at the end of stable LR (trapezoidal schedule only)


@dataclass
class TrainerConfigV2(BaseJsonConfig):
    opt: OptimizationConfig
    lrs: LRSchedulerConfig
    log: LoggingConfig
    rt: RuntimeContext
    # Dataloader
    iter_mode: Literal["infinite", "single-batch"] = "infinite"
    # Timer
    enable_cuda_timer: bool = False

@dataclass
class TrainerConfig(BaseJsonConfig):
    # Optimization
    num_steps: int
    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    weight_decay_base_depth: int | None = None  # if set, scale wd by (base_depth / n_layer)**2
    precision: str = "bf16"  # requested; resolved on RuntimeContext
    grad_clip_norm: float | None = 1.0
    device: str = "auto"  # requested device: "auto" | "cpu" | "cuda"
    fused_adamw: bool | None = None  # None = auto: True on CUDA, False on CPU

    # Runtime and Reproducibility
    use_compile: bool = False
    local_rank: int = 0  # set at runtime from LOCAL_RANK env var
    seed: int = 42

    # Dataloader
    iter_mode: Literal["infinite", "single-batch"] = "infinite"

    # LR Scheduler
    lr_schedule: str | None = None  # "none", "cosine", "linear", "trapezoidal"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0
    decay_steps: int | None = None  # only used for "trapezoidal"

    # Trackers / Logging
    enable_tb: bool = False
    net_log_freq: int = -1
    sys_log_freq: int = -1
    eval_log_freq: int = -1
    ckpt_log_freq: int = -1
    keep_last_n: int | None = 3
    best_eval_nll_tol: float = 1e-4
    ckpt_at_stable_end: bool | None = None  # if True, also save a checkpoint at the end of stable LR (trapezoidal schedule only)

    # Timer
    enable_cuda_timer: bool = False

    # Derived Args
    accum_steps: int = field(init=False, default=1)
    ## accum_steps is derived at runtime from
    ## DataLoaderConfig.train_global_batch_size + train_batch_size + world_size.
    ## Kept on TrainerConfig so Trainer can read self.cfg.accum_steps at train time.

    # --- PRIVATE METHODS ---
    def __post_init__(self) -> None:
        self._validate_lr_scheduler()

    def _validate_lr_scheduler(self) -> None:
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be > 0; got {self.num_steps}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0; got {self.lr}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0; got {self.weight_decay}")
        if (
            self.weight_decay_base_depth is not None
            and self.weight_decay_base_depth <= 0
        ):
            raise ValueError(
                "weight_decay_base_depth must be > 0 when set; "
                f"got {self.weight_decay_base_depth}"
            )

        try:
            LRSchedule(self.lr_schedule)
        except ValueError as e:
            allowed = [s.value for s in LRSchedule]
            raise ValueError(
                f"Unsupported lr_schedule: {self.lr_schedule}; must be one of {allowed}"
            ) from e

        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0; got {self.warmup_steps}")
        if self.warmup_steps > self.num_steps:
            raise ValueError(
                f"warmup_steps must be <= num_steps (={self.num_steps}); got {self.warmup_steps}"
            )

        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0,1]; got {self.min_lr_ratio}")

        if self.lr_schedule == LRSchedule.TRAPEZOIDAL:
            if self.decay_steps is None:
                raise ValueError("decay_steps must be set for trapezoidal schedule")

            decay_steps = int(self.decay_steps)
            if not (0 < decay_steps <= self.num_steps):
                raise ValueError(
                    f"decay_steps must be in (0, num_steps] for trapezoidal; got {decay_steps}"
                )
            if self.warmup_steps + decay_steps > self.num_steps:
                raise ValueError(
                    f"warmup_steps ({self.warmup_steps}) + decay_steps ({decay_steps}) "
                    f"exceeds num_steps ({self.num_steps})"
                )

        # If schedule is none, min_lr_ratio doesn't matter.
        if self.lr_schedule == LRSchedule.NONE:
            self.min_lr_ratio = 1.0

        # Default to saving a checkpoint at the end of stable LR for trapezoidal schedule
        if self.ckpt_at_stable_end is None:
            self.ckpt_at_stable_end = self.lr_schedule == LRSchedule.TRAPEZOIDAL

    @property
    def decay_start_step(self) -> int | None:
        if self.lr_schedule != LRSchedule.TRAPEZOIDAL or self.decay_steps is None:
            return None
        return self.num_steps - int(self.decay_steps)

    @classmethod
    def _postprocess_loaded_data(cls, data: dict[str, Any]) -> dict[str, Any]:
        # Legacy migration: accum_steps used to be user-set; it is now derived at
        # runtime from DataLoaderConfig.train_global_batch_size + world_size.
        data.pop("accum_steps", None)
        return data


# =============================================================================
# RUNTIME CONTEXT
# -----------------------------------------------------------------------------
# Single source of truth for device + DDP runtime facts. Resolves the requested
# device from the config (the logic that used to live in
# TrainerConfig._configure_device) and exposes the resolved device / precision /
# fused_adamw / use_compile alongside the DDP flags.
#
# NOTE (migration): experiments.py currently reads cfg.device / cfg.precision /
# cfg.fused_adamw / cfg.use_compile / cfg.device_name to build the model,
# optimizer and scaler *before* the Trainer exists. In the full migration those
# reads must come from a RuntimeContext built early (RuntimeContext.from_config)
# instead of from TrainerConfig.
# =============================================================================
class RuntimeContext:
    def __init__(
        self,
        device: str,
        device_name: str,
        precision: str,
        fused_adamw: bool,
        use_compile: bool,
        local_rank: int,
        is_main: bool,
        world_size: int,
        is_ddp: bool,
        is_distributed_: bool,
    ):
        # --- Resolved device / execution config ---
        self.device = device
        self.device_name = device_name
        self.precision = precision
        self.fused_adamw = fused_adamw
        self.use_compile = use_compile

        # --- DDP facts ---
        self.local_rank = local_rank
        self.is_main = is_main
        self.world_size = world_size
        self.is_ddp = is_ddp
        self.is_distributed = is_distributed_

    @classmethod
    def from_config(
        cls, cfg: TrainerConfig, model: torch.nn.Module | None = None
    ) -> "RuntimeContext":
        """Resolve the requested device config into concrete runtime values.

        `model` is optional so the context can be built *early* (before the model
        is moved to device / wrapped in DDP). When absent, `is_ddp` falls back to
        `is_distributed()`; call `bind_model()` after wrapping to make it exact.
        """
        local_rank = get_local_rank()
        precision = cfg.precision
        use_compile = cfg.use_compile
        fused_adamw = cfg.fused_adamw

        # Force CPU mode if requested or CUDA is unavailable.
        if cfg.device == "cpu" or not torch.cuda.is_available():
            device = "cpu"
            precision = "fp32"
            device_name = "cpu"
            use_compile = False
            if fused_adamw is None:
                fused_adamw = False
        else:
            # In DDP each process owns one GPU identified by local_rank.
            if is_distributed():
                torch.cuda.set_device(local_rank)
                device_index = local_rank
            else:
                device_index = torch.cuda.current_device()
            device = f"cuda:{device_index}"
            device_name = torch.cuda.get_device_name(device_index).lower()

            # Heuristic defaults by GPU generation.
            if "t4" in device_name:
                precision = "fp16"
            elif "a100" in device_name:
                precision = "bf16"
            elif "v100" in device_name:
                precision = "fp16"

            if fused_adamw is None:
                fused_adamw = True

        return cls(
            device=device,
            device_name=device_name,
            precision=precision,
            fused_adamw=fused_adamw,
            use_compile=use_compile,
            local_rank=local_rank,
            is_main=is_main_process(),
            world_size=get_world_size(),
            is_ddp=is_ddp_model(model) if model is not None else is_distributed(),
            is_distributed_=is_distributed(),
        )

    def bind_model(self, model: torch.nn.Module) -> "RuntimeContext":
        """Recompute `is_ddp` from the actual (post-wrapping) model."""
        self.is_ddp = is_ddp_model(model)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "device_name": self.device_name,
            "is_distributed": self.is_distributed,
            "is_main_process": self.is_main,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "is_ddp_model": self.is_ddp,
        }


# =============================================================================
# TRAINER STATE
# -----------------------------------------------------------------------------
# Mutable training progress + best-checkpoint tracking. Owns its own
# (de)serialization so Trainer.state_dict / load_state_dict just delegate.
# =============================================================================
@dataclass
class TrainerState:
    step_idx: int = 0
    tokens_seen_total: int = 0
    consumed_samples: int = 0
    best_eval_nll: float = float("inf")
    best_step_idx: int = -1

    def advance(self) -> None:
        self.step_idx += 1

    def update(self, tokens: int, samples: int) -> None:
        self.tokens_seen_total += tokens
        self.consumed_samples += samples

    def update_best(self, eval_nll: float, step_idx: int) -> None:
        self.best_eval_nll = float(eval_nll)
        self.best_step_idx = int(step_idx)

    def state_dict(self) -> dict[str, Any]:
        """Get trainer state as a dictionary."""
        return {
            "step_idx": int(self.step_idx),
            "tokens_seen_total": int(self.tokens_seen_total),
            "consumed_samples": int(self.consumed_samples),
            "best_eval_nll": float(self.best_eval_nll),
            "best_step_idx": int(self.best_step_idx),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load trainer state from a dictionary."""
        self.step_idx = int(state.get("step_idx", 0))
        self.tokens_seen_total = int(state.get("tokens_seen_total", 0))
        self.best_eval_nll = float(state.get("best_eval_nll", float("inf")))
        self.best_step_idx = int(state.get("best_step_idx", -1))
        self.consumed_samples = int(state.get("consumed_samples", 0))


# =============================================================================
# STEP TIMERS
# -----------------------------------------------------------------------------
# Bundles the wall-clock and (optional) CUDA timer so the engine doesn't repeat
# `if timer is not None` guards. Both may be absent (e.g. on non-main ranks).
# =============================================================================
class StepTimers:
    def __init__(self, enable_wall: bool, enable_cuda: bool):
        self.wall = make_timer("wall") if enable_wall else None
        self.cuda = make_timer("cuda_sync") if enable_cuda else None

    def start(self) -> None:
        if self.wall is not None:
            self.wall.start()
        if self.cuda is not None:
            self.cuda.start()

    def stop(self) -> None:
        if self.wall is not None:
            self.wall.stop()
        if self.cuda is not None:
            self.cuda.stop()

    @property
    def wall_ms(self) -> float:
        return self.wall.elapsed_ms() if self.wall is not None else float("nan")


# =============================================================================
# METRICS COLLECTOR
# -----------------------------------------------------------------------------
# Owns metric computation (network / system / training diagnostics) and the
# cross-GPU reduction of raw step counters. Holds refs to the shared deps so the
# call sites stay short.
# =============================================================================
class MetricsCollector:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        rt: RuntimeContext,
        timers: StepTimers,
    ):
        self.model = model
        self.optimizer = optimizer
        self.rt = rt
        self.timers = timers

    def reduce_step_metrics(
        self,
        loss_sum: torch.Tensor,
        tokens: int,
        samples: int,
    ) -> tuple[torch.Tensor, int, int]:
        tokens_t = torch.tensor(tokens, device=self.rt.device, dtype=torch.long)
        samples_t = torch.tensor(samples, device=self.rt.device, dtype=torch.long)

        apply_all_reduce_if_distributed(loss_sum)
        apply_all_reduce_if_distributed(tokens_t)
        apply_all_reduce_if_distributed(samples_t)

        return loss_sum, int(tokens_t.item()), int(samples_t.item())

    def network(self) -> dict[str, Any]:
        return {
            "grad_zero_frac": float(compute_grad_zero_frac(self.model)),
            "grad_norm": (gn_pre := float(compute_grad_norm(self.model))),
            "param_norm": (pn_pre := float(compute_param_norm(self.model))),
            "grad_to_param_ratio": float(compute_grad_to_param_ratio(gn_pre, pn_pre)),
        }

    def system(self, tokens: int) -> dict[str, Any]:
        is_cuda = str(self.rt.device).startswith("cuda")

        # Peak GPU memory allocated (in GB)
        metrics = {
            "peak_alloc_gb": float(
                torch.cuda.max_memory_allocated() / 1024**3 if is_cuda else 0.0
            ),
        }

        # CUDA time (GPU compute only)
        if self.timers.cuda is not None:
            cuda_ms = self.timers.cuda.elapsed_ms()

            if cuda_ms > 0:
                cuda_tokens_per_sec_per_gpu = (tokens / self.rt.world_size) / (
                    cuda_ms / 1e3
                )
                cuda_tokens_per_sec = tokens / (cuda_ms / 1e3)
            else:
                cuda_tokens_per_sec_per_gpu = float("nan")
                cuda_tokens_per_sec = float("nan")

            metrics["cuda_step_ms"] = float(cuda_ms)
            metrics["cuda_tokens_per_sec_per_gpu"] = float(cuda_tokens_per_sec_per_gpu)
            metrics["cuda_tokens_per_sec"] = float(cuda_tokens_per_sec)

        return metrics

    def training(
        self,
        state: TrainerState,
        loss_sum: torch.Tensor,
        tokens: int,
    ) -> dict[str, Any]:
        nll = float((loss_sum / max(1, tokens)).item())
        ppl = math.exp(nll) if nll < 20 else float("inf")
        wall_ms = self.timers.wall_ms
        tokens_per_sec_per_gpu = (
            (tokens / self.rt.world_size) / (wall_ms / 1e3)
            if wall_ms > 0
            else float("nan")
        )
        tokens_per_sec = tokens / (wall_ms / 1e3) if wall_ms > 0 else float("nan")

        return {
            "step": int(state.step_idx),
            "loss_sum": float(loss_sum.item()),
            "nll": nll,
            "ppl": ppl,
            "tokens": int(tokens),
            "tokens_seen_total": int(state.tokens_seen_total),
            "step_ms": float(wall_ms),
            "tokens_per_sec": float(tokens_per_sec),
            "tokens_per_gpu": int(
                tokens / self.rt.world_size
            ),  # estimate of tokens processed per GPU for this step
            "tokens_per_sec_per_gpu": float(tokens_per_sec_per_gpu),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }


# =============================================================================
# METRICS REPORTER
# -----------------------------------------------------------------------------
# Centralizes the two logging channels and their gating:
#   - structured tracking (run.log_metrics / run.log_tb) => tracking_enabled
#   - console reporting (make_trainer_logger) => console_enabled (main rank)
# Mutable across attach_run so the engine can hold a stable reference.
# =============================================================================
class MetricsReporter:
    def __init__(self, run: Run | None, is_main: bool, enable_tb: bool):
        self.is_main = is_main
        self.enable_tb = enable_tb
        self.console_enabled = is_main
        self.attach_run(run)

    def attach_run(self, run: Run | None) -> None:
        self.run = run
        self.tracking_enabled = (run is not None) and self.is_main
        self.logger = make_trainer_logger(run)

    # --- structured tracking (jsonl + optional tensorboard) ---
    def log_metrics(self, cat2metrics: dict[str, Any], step: int) -> None:
        if not self.tracking_enabled:
            return
        self.run.log_metrics(cat2metrics, step)
        if self.enable_tb:
            self.run.log_tb(cat2metrics, step)

    # --- console reporting (main rank only) ---
    def log_start(self, **kwargs) -> None:
        if self.console_enabled:
            self.logger.log_start(**kwargs)

    def log_train_console(self, step: int, m: dict[str, Any]) -> None:
        if self.console_enabled:
            self.logger.log_train_step(
                step=step,
                nll=m["nll"],
                ppl=m["ppl"],
                tokens_seen_total=m["tokens_seen_total"],
                tokens_per_sec=m["tokens_per_sec"],
                step_ms=m["step_ms"],
                lr=m["lr"],
                level=logging.INFO,
            )

    def log_eval_console(self, step: int, m: dict[str, Any]) -> None:
        if self.console_enabled:
            self.logger.log_eval_step(
                step=step,
                nll=m["nll"],
                ppl=m["ppl"],
                tokens=m["tokens"],
            )

    def log_checkpoint_console(self, msg: str) -> None:
        if self.console_enabled:
            self.logger.log_checkpoint(msg)


# =============================================================================
# CHECKPOINT COORDINATOR
# -----------------------------------------------------------------------------
# Wraps CheckpointManager AND the save policy (step cadence, trapezoidal
# stable-end, best-eval, final). Only exists when checkpointing is enabled;
# Trainer treats `ckpt_coord is None` as "checkpointing disabled".
# =============================================================================
class CheckpointCoordinator:
    def __init__(self, manager: CheckpointManager, cfg: TrainerConfig):
        self.manager = manager
        self.cfg = cfg

    def save(
        self,
        state: TrainerState,
        name: str,
        resume_step_idx: int | None = None,
        log_step_idx: int | None = None,
    ) -> Path:
        trainer_state = state.state_dict()
        if resume_step_idx is not None:
            # Use provided resume_step_idx for the checkpoint's step index,
            # instead of the current trainer state step_idx.
            trainer_state["step_idx"] = int(resume_step_idx)
        return self.manager.save(trainer_state, name, log_step_idx=log_step_idx)

    def maybe_save_step(self, state: TrainerState) -> bool:
        """Step-wise cadence checkpoint. Resumes from the *next* optimization step."""
        step = state.step_idx
        if (
            (self.cfg.ckpt_log_freq > 0)
            and (step > 0)  # Avoid saving checkpoint at step_idx=0
            and (step % self.cfg.ckpt_log_freq == 0)
        ):
            self.save(
                state,
                f"step_{step}.pt",
                resume_step_idx=step + 1,
                log_step_idx=step,
            )
            return True
        return False

    def save_trapezoidal(self, state: TrainerState) -> Path:
        """Checkpoint after the last step of the trapezoidal stable phase."""
        return self.save(
            state,
            CKPT_FILES.trapezoidal_ckpt,
            resume_step_idx=self.cfg.decay_start_step,
            log_step_idx=state.step_idx,
        )

    def maybe_save_best(self, state: TrainerState, eval_nll: float) -> bool:
        """Save a new best checkpoint if eval nll improved beyond tolerance."""
        if eval_nll < state.best_eval_nll - self.cfg.best_eval_nll_tol:
            state.update_best(eval_nll, state.step_idx)
            self.save(
                state,
                CKPT_FILES.best_ckpt,
                resume_step_idx=state.step_idx + 1,
                log_step_idx=state.step_idx,
            )
            return True
        return False

    def save_last(self, state: TrainerState) -> None:
        """Final checkpoint at the end of training."""
        if self.cfg.ckpt_log_freq > 0:
            self.save(
                state,
                CKPT_FILES.last_ckpt,
                resume_step_idx=state.step_idx,
                log_step_idx=state.step_idx - 1,
            )


# =============================================================================
# EVALUATOR
# -----------------------------------------------------------------------------
# Pure eval loop over a dataloader (forward + cross-GPU reduce). Reporting and
# best-checkpoint decisions are orchestrated by Trainer, not here.
# =============================================================================
class Evaluator:
    def __init__(self, model: torch.nn.Module, rt: RuntimeContext):
        self.model = model
        self.rt = rt

    @torch.no_grad()
    def evaluate(self, eval_dl) -> dict[str, Any]:
        self.model.eval()

        total_loss = torch.zeros((), device=self.rt.device, dtype=torch.float64)
        total_tokens = torch.zeros((), device=self.rt.device, dtype=torch.long)

        for idx, targets in eval_dl:
            idx = idx.to(self.rt.device, non_blocking=True)
            targets = targets.to(self.rt.device, non_blocking=True)

            out = self.model(idx, targets, loss_reduction="sum")
            total_loss += out.loss.detach().to(torch.float64)
            total_tokens += targets.numel()
            # NOTE: assumes all tokens are valid, i.e. no padding tokens that should be ignored

        apply_all_reduce_if_distributed(total_loss)
        apply_all_reduce_if_distributed(total_tokens)

        total_loss = float(total_loss.item())
        total_tokens = int(total_tokens.item())

        avg_nll = total_loss / max(1, total_tokens)
        ppl = math.exp(avg_nll) if avg_nll < 20 else float("inf")

        return {
            "nll": avg_nll,
            "ppl": ppl,
            "tokens": total_tokens,
        }


# =============================================================================
# TRAIN STEP RUNNER (ENGINE)
# -----------------------------------------------------------------------------
# The training heart: micro-step forward/backward, grad accumulation with DDP
# no_sync, unscale/clip, optimizer step, and per-step metric collection. Returns
# the category->metrics dict for the step (empty on non-main ranks). Does NOT
# log — Trainer routes the returned metrics to the reporter.
# =============================================================================
class TrainStepRunner:
    def __init__(
        self,
        cfg: TrainerConfig,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: torch.cuda.amp.GradScaler,
        rt: RuntimeContext,
        timers: StepTimers,
        collector: MetricsCollector,
        reporter: MetricsReporter,
        train_iter=None,
    ):
        self.cfg = cfg
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.rt = rt
        self.timers = timers
        self.collector = collector
        self.reporter = reporter  # only read for the tracking gate on network diagnostics
        self.train_iter = train_iter

    def set_train_iter(self, train_iter) -> None:
        self.train_iter = train_iter

    def micro_step(self, idx, targets) -> torch.Tensor:
        # Forward (use AMP if precision = "fp16" or "bf16")
        with make_autocast_context(self.rt.device, self.rt.precision):
            out = self.model(idx, targets, loss_reduction="sum")
            loss_sum_tokens = out.loss

        # Scale loss for backward:
        # - divide by tokens => token-mean gradient
        # - divide by accum_steps => correct grad accumulation equivalence
        loss_for_backward = (
            loss_sum_tokens / max(1, targets.numel())
        ) / self.cfg.accum_steps

        # Backward (scale only for fp16)
        if self.scaler.is_enabled():
            self.scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()

        return loss_sum_tokens.detach()

    def optimizer_step(self, state: TrainerState) -> dict[str, dict[str, Any]]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        # 1) Init counters and data vars
        if self.rt.is_main and str(self.rt.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        self.timers.start()

        loss_sum: torch.Tensor = torch.zeros(
            (), device=self.rt.device, dtype=torch.float64
        )  # accumulate losses on device
        tokens: int = 0
        samples: int = 0
        cat2metrics: dict[str, dict[str, Any]] = {}

        # 2) Grad Accumulation
        for micro_idx in range(self.cfg.accum_steps):
            ## Sample the next batch of indices
            idx, targets = next(self.train_iter)
            idx, targets = idx.to(self.rt.device), targets.to(self.rt.device)

            ## Skip gradient all-reduce on non-final micro-steps (DDP optimisation)
            skip_sync = self.rt.is_ddp and micro_idx < self.cfg.accum_steps - 1
            ctx = self.model.no_sync() if skip_sync else nullcontext()
            with ctx:
                ## Forward/Backward Pass
                loss_sum += self.micro_step(idx, targets).to(torch.float64)
                tokens += int(targets.numel())  # assumes no padding
                samples += idx.size(0)

        # NOTE: skip allreduce on non-final micro-steps to avoid
        # redundant cross-GPU gradient syncs during accumulation.
        # DDP normally syncs after every backward(); no_sync() defers
        # that until the final micro-step, reducing communication by
        # a factor of accum_steps.

        # 3) Pre-Step
        ## fp16: unscale before grad stats / clipping
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)

        ## Optional grad clipping
        if self.cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip_norm
            )

        ## Network diagnostics (rank 0 only)
        if (
            self.reporter.tracking_enabled
            and (self.cfg.net_log_freq > 0)
            and (state.step_idx > 0)  # Avoid logging network diagnostics at step_idx=0
            and (state.step_idx % self.cfg.net_log_freq == 0)
        ):
            cat2metrics[METRIC_CATS.network] = self.collector.network()

        # 4) Optimizer step
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.timers.stop()

        # 5) Post-step metrics
        ## All-reduce step metrics across GPUs for consistent logging (no-op single GPU)
        loss_sum, tokens, samples = self.collector.reduce_step_metrics(
            loss_sum, tokens, samples
        )

        state.update(tokens, samples)

        if not self.rt.is_main:
            return {}  # Only the main process computes and logs metrics

        ## Training Metrics (always computed)
        cat2metrics[METRIC_CATS.train] = self.collector.training(state, loss_sum, tokens)

        ## System Diagnostics
        if (
            (self.cfg.sys_log_freq > 0)
            and (state.step_idx > 0)  # Avoid logging system diagnostics at step_idx=0
            and (state.step_idx % self.cfg.sys_log_freq == 0)
        ):
            cat2metrics[METRIC_CATS.system] = self.collector.system(tokens)

        return cat2metrics


# =============================================================================
# TRAINER (ORCHESTRATOR)
# -----------------------------------------------------------------------------
# Receives configs + collaborators, wires them, and exposes the public API.
# Owns only the top-level train() loop and thin delegating API methods.
# =============================================================================
class Trainer:
    def __init__(
        self,
        cfg: TrainerConfig,
        model: torch.nn.Module,  # already wrapped (DDP + compile)
        raw_model: torch.nn.Module,  # unwrapped, used by CheckpointManager
        optimizer: torch.optim.Optimizer,
        scaler: torch.cuda.amp.GradScaler,
        lr_scheduler: Any,
        train_dl=None,
        eval_dl=None,
        run: Run | None = None,
        runtime: RuntimeContext | None = None,
    ):
        # --- Key Attributes ---
        self.cfg = cfg
        self.model = model
        self.raw_model = raw_model
        self.optimizer = optimizer
        self.scaler = scaler
        self.lr_scheduler = lr_scheduler
        self.train_dl = train_dl
        self.eval_dl = eval_dl
        self.run = run

        # --- Runtime Context (resolves device + DDP facts) ---
        # Accept a context built early by the caller (so the model was moved to
        # device / wrapped using the SAME resolved values); otherwise build one.
        # Either way, bind the actual wrapped model so is_ddp is exact.
        self.rt = runtime if runtime is not None else RuntimeContext.from_config(cfg, model)
        self.rt.bind_model(model)
        self.device = self.rt.device  # convenience alias

        # --- Training State ---
        self.state = TrainerState()

        # --- Timers ---
        self.timers = StepTimers(
            enable_wall=self.rt.is_main,
            enable_cuda=(
                self.rt.is_main
                and self.rt.device.startswith("cuda")
                and cfg.enable_cuda_timer
            ),
        )

        # --- Metrics collection + reporting ---
        self.collector = MetricsCollector(model, optimizer, self.rt, self.timers)
        self.reporter = MetricsReporter(
            run, is_main=self.rt.is_main, enable_tb=cfg.enable_tb
        )

        # --- Evaluation ---
        self.evaluator = Evaluator(model, self.rt)

        # --- Checkpointing (main process + run only) ---
        self.ckpt_coord = self._create_ckpt_coord(run)

        # --- Training engine ---
        self.engine = TrainStepRunner(
            cfg=cfg,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            rt=self.rt,
            timers=self.timers,
            collector=self.collector,
            reporter=self.reporter,
            train_iter=self._init_train_iter(train_dl, cfg.iter_mode),
        )

    # -------------------------------------------------------------------------
    # STATE DICT (delegates to TrainerState)
    # -------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return self.state.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.state.load_state_dict(state)

    # -------------------------------------------------------------------------
    # PUBLIC API
    # -------------------------------------------------------------------------
    def train(self, max_steps: int | None = None):
        # PRE-TRAINING SETUP
        # Determine target total steps and remaining steps
        target_total = self.cfg.num_steps if max_steps is None else max_steps
        remaining_steps = target_total - self.state.step_idx
        if remaining_steps <= 0:
            raise ValueError(
                f"Training already complete or beyond target. "
                f"Current step_idx={self.state.step_idx}, target_total={target_total}. "
                f"To continue training, pass max_steps > {self.state.step_idx}."
            )

        # Log model metadata on first run — main process only
        if (
            self.reporter.tracking_enabled
            and (self.state.step_idx == 0)
            and (self.run is not None)
        ):
            self.run.log_metadata(
                self.raw_model.cfg, METADATA_FILES.model_config, format="json"
            )
            self.run.log_metadata(
                get_model_class_info(self.raw_model),
                METADATA_FILES.model_class,
                format="json",
            )
            self.run.log_metadata(
                self.cfg, METADATA_FILES.trainer_config, format="json"
            )

        self.reporter.log_start(
            model_params=f"{sum(p.numel() for p in self.raw_model.parameters()):,}",
            n_layer=self.raw_model.cfg.n_layer,
            n_embd=self.raw_model.cfg.n_embd,
            vocab_size=f"{self.raw_model.cfg.vocab_size:,}",
            device=self.rt.device,
            device_name=self.rt.device_name,
            world_size=self.rt.world_size,
            precision=self.rt.precision,
            max_num_steps=target_total,
            remaining_steps=remaining_steps,
            accum_steps=self.cfg.accum_steps,
            lr=self.cfg.lr,
            step_idx=self.state.step_idx,
            warmup_steps=self.cfg.warmup_steps,
            lr_schedule=self.cfg.lr_schedule or "none",
            weight_decay=self.cfg.weight_decay,
            weight_decay_base_depth=self.cfg.weight_decay_base_depth,
            using_mup=self.raw_model.cfg.using_mup,
            mup_base_width=self.raw_model.cfg.mup_base_width,
        )

        # MAIN TRAINING LOOP
        for _ in range(remaining_steps):
            # Optimize
            cat2metrics = self.engine.optimizer_step(self.state)
            if cat2metrics:  # main process only
                self.reporter.log_metrics(cat2metrics, self.state.step_idx)
                train_metrics = cat2metrics.get(METRIC_CATS.train, {})
                if train_metrics:
                    self.reporter.log_train_console(self.state.step_idx, train_metrics)

            # Did optimization step idx reach the end of the stable phase?
            is_trapezoidal_ckpt_step = (
                self.cfg.ckpt_at_stable_end
                and self.cfg.decay_start_step is not None
                and (self.state.step_idx == self.cfg.decay_start_step - 1)
            )

            # Evaluation
            if (self.eval_dl is not None) and (
                (
                    (self.cfg.eval_log_freq > 0)
                    and (
                        (
                            self.state.step_idx % self.cfg.eval_log_freq == 0
                        )  # regular eval interval
                        or (
                            self.state.step_idx == target_total - 1
                        )  # always eval at the last step
                    )
                )
                or is_trapezoidal_ckpt_step  # for trapezoidal lr schedule
            ):
                self._run_eval_cycle()

            # Checkpointing
            if self.ckpt_coord is not None:
                ## Step-wise cadence
                self.ckpt_coord.maybe_save_step(self.state)
                ## Only for Trapezoidal LR Schedule: checkpoint after last stable step
                if is_trapezoidal_ckpt_step:
                    self.ckpt_coord.save_trapezoidal(self.state)

            # Update LR
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            # Advance global step index
            self.state.advance()

        # POST-TRAINING LOGGING
        # Always save a final checkpoint at the end of training if enabled
        if self.ckpt_coord is not None:
            self.ckpt_coord.save_last(self.state)

    def evaluate(self, eval_dl) -> dict[str, Any]:
        return self.evaluator.evaluate(eval_dl)

    def save_checkpoint(
        self,
        name: str,
        resume_step_idx: int | None = None,
        log_step_idx: int | None = None,
    ) -> Path:
        if self.ckpt_coord is None:
            raise RuntimeError(
                "Cannot save checkpoint when checkpointing is disabled. "
                "Attach Trainer to a run using trainer.attach_run(run) to enable checkpointing."
            )
        return self.ckpt_coord.save(
            self.state, name, resume_step_idx=resume_step_idx, log_step_idx=log_step_idx
        )

    def attach_run(self, run: Run) -> None:
        self.run = run
        self.reporter.attach_run(run)
        self.ckpt_coord = self._create_ckpt_coord(run)

    def attach_dataloaders(self, train_dl=None, eval_dl=None, iter_mode=None) -> None:
        self.train_dl = train_dl
        self.eval_dl = eval_dl
        iter_mode = iter_mode or self.cfg.iter_mode
        self.engine.set_train_iter(self._init_train_iter(train_dl, iter_mode))

    def get_runtime_info(self) -> dict[str, Any]:
        return self.rt.to_dict()

    # -------------------------------------------------------------------------
    # PRIVATE — EVAL/CHECKPOINT ORCHESTRATION
    # -------------------------------------------------------------------------
    def _run_eval_cycle(self) -> dict[str, Any]:
        if self.eval_dl is None:
            raise RuntimeError("Cannot evaluate because Trainer.eval_dl is None")

        # All-reduce eval metrics across GPUs (no-op single GPU)
        eval_metrics = self.evaluator.evaluate(self.eval_dl)

        # Log eval metrics to trackers + console (gating handled by reporter)
        self.reporter.log_metrics(
            {METRIC_CATS.eval: eval_metrics}, self.state.step_idx
        )
        self.reporter.log_eval_console(self.state.step_idx, eval_metrics)

        # New best checkpoint based on eval nll improvement beyond tolerance
        if self.ckpt_coord is not None:
            improved = self.ckpt_coord.maybe_save_best(self.state, eval_metrics["nll"])
            if improved:
                self.reporter.log_checkpoint_console(
                    f"New best checkpoint at step {self.state.step_idx}"
                )
                # NOTE: resuming from the best checkpoint starts at the next optimization step

        return eval_metrics

    # -------------------------------------------------------------------------
    # PRIVATE — INIT HELPERS
    # -------------------------------------------------------------------------
    def _create_ckpt_coord(self, run: Run | None) -> CheckpointCoordinator | None:
        """Build a checkpoint coordinator bound to the active run's checkpoint dir.

        Returns None when checkpointing is disabled (no run, or non-main rank).
        """
        if run is None or not self.rt.is_main:
            return None
        manager = CheckpointManager(
            run.checkpoints_dir,
            self.raw_model,
            self.optimizer,
            self.scaler,
            self.lr_scheduler,
            keep_last_n=self.cfg.keep_last_n,
        )
        return CheckpointCoordinator(manager, self.cfg)

    def _init_train_iter(self, train_dl, iter_mode):
        if train_dl is None:
            return None
        return make_train_iterator(train_dl, iter_mode)
