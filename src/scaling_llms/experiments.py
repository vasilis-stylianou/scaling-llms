# experiments.py
#
# TrainerConfig does not resolve the device: build_trainer constructs a
# RuntimeContext EARLY and uses it to move the model to device, wrap DDP, and build
# the optimizer/scaler with the resolved precision/fused_adamw. The same context
# is then handed to the Trainer (runtime=rt) so device facts are resolved exactly
# once.

from __future__ import annotations

import json
import math
import pandas as pd
from typing import Any

from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from scaling_llms.checkpointing import instantiate_model_from_run
from scaling_llms.constants import CKPT_FILES, METADATA_FILES
from scaling_llms.data import DataLoaderConfig, get_dataloaders, get_vocab_size
from scaling_llms.distributed import barrier_if_distributed, get_world_size, is_distributed, is_main_process
from scaling_llms.models import GPTConfig, GPTModel
from scaling_llms.registries import (
    DatasetIdentity,
    DatasetRegistry,
    RunIdentity,
    RunRegistry,
)
from scaling_llms.registries.runs.registry import RunStatus
from scaling_llms.tracking.run import Run
from scaling_llms.trainer import RuntimeContext, Trainer, TrainerConfig
from scaling_llms.utils.io import load_module_from_path
from scaling_llms.lr_schedulers import make_lr_lambda, make_lr_schedule
from scaling_llms.utils.training import make_adamw_optimizer, set_determinism

# =============================================================================
# Shared functions
# =============================================================================
def build_raw_model(
    *,
    seq_len: int,
    vocab_size: int,
    gpt_hparams: dict[str, Any],
) -> GPTModel:
    model_cfg = GPTConfig(
        seq_len=seq_len,
        vocab_size=vocab_size,
        **gpt_hparams,
    )
    return GPTModel(model_cfg)


def build_trainer(
    cfg: TrainerConfig,
    raw_model: torch.nn.Module,
    train_dl=None,
    eval_dl=None,
    run=None,
) -> Trainer:
    """
    Owns the full setup order:
      0. resolve RuntimeContext (device / precision / fused_adamw) EARLY
      1. move raw_model to device
      2. wrap with DDP if is distributed
      3. compile if use_compile
      4. create optimizer, scaler, LR schedule (using resolved runtime values)
      5. construct Trainer (handing it the same RuntimeContext)
    """
    # Ensure determinism before any GPU work
    # (e.g. in DDP all models must have same initial weights)
    set_determinism(cfg.seed)

    # 0. Resolve runtime config once. Built from raw_model (pre-wrap), so is_ddp
    #    is provisional here — Trainer.bind_model fixes it after wrapping.
    rt = RuntimeContext.from_config(cfg, raw_model)

    # 1. Move to device
    raw_model.to(rt.device)

    # 2. DDP
    model = raw_model
    if is_distributed():
        model = DDP(model, device_ids=[rt.local_rank])

    # 3. Compile
    if rt.use_compile:
        model = torch.compile(model)

    # Make is_ddp reflect the wrapped model.
    rt.bind_model(model)

    # 4. Training objects (use resolved runtime values, not the raw config)
    scaler = torch.cuda.amp.GradScaler(
        enabled=(rt.precision == "fp16") and rt.device.startswith("cuda")
    )
    optimizer = make_adamw_optimizer(
        raw_model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        beta1=cfg.beta1,
        beta2=cfg.beta2,
        fused=rt.fused_adamw,
        n_layer=raw_model.cfg.n_layer,
        weight_decay_base_depth=cfg.weight_decay_base_depth,
    )
    # Built right after the optimizer so it captures the configured base LRs
    # (per param group, e.g. muP). LR for step k = base_lr * lambda(k).
    lr_schedule = make_lr_schedule(
        optimizer,
        lr_schedule=cfg.lr_schedule,
        num_steps=cfg.num_steps,
        warmup_steps=cfg.warmup_steps,
        min_lr_ratio=cfg.min_lr_ratio,
        decay_steps=cfg.decay_steps,
    )

    # 5. Trainer (reuse the same resolved RuntimeContext)
    return Trainer(
        cfg=cfg,
        model=model,
        raw_model=raw_model,
        optimizer=optimizer,
        scaler=scaler,
        lr_schedule=lr_schedule,
        train_dl=train_dl,
        eval_dl=eval_dl,
        run=run,
        runtime=rt,
    )


def load_training_state(
    ckpt: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    device: str,
) -> dict[str, Any]:
    """
    Restore optimizer/scaler state into already-constructed training objects and
    return the trainer state. Assumes ckpt was loaded with map_location='cpu'.

    No LR schedule state is restored: the LR is derived from the returned
    step_idx. (Checkpoints written before StepLRSchedule also contain an
    "lr_scheduler" entry; it is ignored.)
    """

    # Optimizer — restore state, then move tensors to device manually
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

    # Scaler
    if (
        scaler is not None
        and scaler.is_enabled()
        and ckpt.get("scaler") is not None
    ):
        scaler.load_state_dict(ckpt["scaler"])

    return ckpt.get("trainer", {})


def load_trainer_from_checkpoint(
    ckpt_run: Run,
    ckpt_filename: str,
    reset_state: bool = False,
    active_run: Run | None = None,
    trainer_cfg: TrainerConfig | None = None,
) -> Trainer:
    """
    Load a checkpoint from disk and restore model weights, optimizer state, etc.

    Returns a Trainer with model moved to device and ready for training or evaluation.

    If reset_state=True, only model weights are loaded; optimizer/scaler and
    trainer state are left at initial values (so training starts at step 0).

    trainer_cfg replaces ckpt_run's saved trainer config (branch: the parent's
    config with overrides); by default the saved one is used.
    """
    cfg = trainer_cfg if trainer_cfg is not None else TrainerConfig.from_json(
        ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.trainer_config)
    )

    # 1. Instantiate raw model on CPU
    raw_model = instantiate_model_from_run(ckpt_run)

    # 2. Read checkpoint once on CPU
    ckpt_path = ckpt_run.artifacts_dir.checkpoint_path(ckpt_filename)
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # 3. Load model weights into raw CPU model
    raw_model.load_state_dict(ckpt["model"])

    # 4. Build trainer; this resolves the device, moves model to device and wraps DDP/compile
    trainer = build_trainer(
        cfg=cfg,
        raw_model=raw_model,
        run=active_run,
    )

    # 5) Restore optimizer / scaler / trainer state from checkpoint and move to
    # device (from the trainer's resolved RuntimeContext). The restored step_idx
    # alone determines the LR of the next step.
    if not reset_state:
        trainer_state = load_training_state(
            ckpt,
            optimizer=trainer.optimizer,
            scaler=trainer.scaler,
            device=trainer.rt.device,
        )
        trainer.load_state_dict(trainer_state)

    return trainer


def init_trainer(
    *,
    dataset_registry: DatasetRegistry,
    dataset_id: DatasetIdentity,
    dl_cfg: DataLoaderConfig,
    trainer_cfg: TrainerConfig,
    gpt_hparams: dict[str, Any],
    run: Run | None = None,
) -> Trainer:
    # NOTE: in DDP only rank 0 prepares
    dl_dict = get_dataloaders(
        dataset_id=dataset_id,
        dataset_registry=dataset_registry,
        dataloader_config=dl_cfg,
        run=run, # if not None, used for printing logs
    )
    if run is not None:
        run.log_metadata(dataset_id, METADATA_FILES.dataset_id, format="json")
        run.log_metadata(dl_cfg, METADATA_FILES.dataloader_config, format="json")

    # Derive accum_steps from the invariant global batch + current topology.
    trainer_cfg.accum_steps = dl_cfg.derive_accum_steps(get_world_size())

    # Seed before building the model: its initialization draws from the global RNG,
    # whose default seed is random per process. (build_trainer seeds again, which
    # only resets the RNG for training.)
    set_determinism(trainer_cfg.seed)
    raw_model = build_raw_model(
        seq_len=dl_cfg.seq_len,
        vocab_size=dl_dict["info"]["vocab_size"],
        gpt_hparams=gpt_hparams,
    )

    return build_trainer(
        cfg=trainer_cfg,
        raw_model=raw_model,
        train_dl=dl_dict["train"],
        eval_dl=dl_dict["eval"],
        run=run,
    )


def build_trainer_from_checkpoint(
    *,
    ckpt_run: Run,
    dataset_registry: DatasetRegistry,
    ckpt_filename: str,
    reset_state: bool,
    active_run: Run | None = None,
    trainer_cfg: TrainerConfig | None = None,
) -> Trainer:
    # Load trainer from checkpoint, which also moves model to device and wraps DDP/compile
    trainer = load_trainer_from_checkpoint(
        ckpt_run,
        ckpt_filename,
        reset_state=reset_state,
        active_run=active_run,
        trainer_cfg=trainer_cfg,
    )

    # Build dataloaders and attach to trainer
    dataset_id = DatasetIdentity.from_json(
        path=ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.dataset_id)
    )
    dl_cfg = DataLoaderConfig.from_json(
        path=ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.dataloader_config),
        overwrite_data={"start_sample_idx": trainer.state.consumed_samples},
    )

    # Re-derive accum_steps against the current topology so the effective batch
    # stays invariant across resumes with different GPU counts.
    trainer.cfg.accum_steps = dl_cfg.derive_accum_steps(get_world_size())

    dl_dict = get_dataloaders(
        dataset_id=dataset_id,
        dataset_registry=dataset_registry,
        dataloader_config=dl_cfg,
        run=active_run,
    )
    trainer.attach_dataloaders(dl_dict["train"], dl_dict["eval"])

    return trainer


def validate_checkpoint_compatibility(
    *,
    ckpt_run: Run,
    target_seq_len: int,
    target_vocab_size: int,
) -> None:
    old_dl_kwargs = json.loads(
        ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.dataloader_config).read_text()
    )
    if old_dl_kwargs["seq_len"] != target_seq_len:
        raise ValueError(
            f"Sequence length mismatch between old run ({old_dl_kwargs['seq_len']}) "
            f"and new run ({target_seq_len}). "
            "Checkpoint loading may fail."
        )

    old_model_kwargs = json.loads(
        ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.model_config).read_text()
    )
    if old_model_kwargs["vocab_size"] != target_vocab_size:
        raise ValueError(
            f"Vocab size mismatch between old run ({old_model_kwargs['vocab_size']}) "
            f"and new run ({target_vocab_size}). "
            "Checkpoint loading may fail."
        )


def build_trainer_from_checkpoint_transfer(
    *,
    ckpt_run: Run,
    ckpt_filename: str,
    dataset_registry: DatasetRegistry,
    dataset_kwargs: dict[str, Any],
    dataloader_kwargs: dict[str, Any],
    active_run: Run | None = None,
) -> Trainer:

    # Load model weights only and reset training state
    trainer = load_trainer_from_checkpoint(
        ckpt_run=ckpt_run,
        ckpt_filename=ckpt_filename,
        reset_state=True, # weights only; skip loading training state
        active_run=active_run,
    )

    # Build dataloaders and attach to trainer
    dataset_id = DatasetIdentity(**dataset_kwargs)
    dl_cfg = DataLoaderConfig(**dataloader_kwargs)

    # Derive accum_steps from the invariant global batch + current topology.
    trainer.cfg.accum_steps = dl_cfg.derive_accum_steps(get_world_size())

    dl_dict = get_dataloaders(
        dataset_id=dataset_id,
        dataset_registry=dataset_registry,
        dataloader_config=dl_cfg,
        run=active_run,
    )
    trainer.attach_dataloaders(dl_dict["train"], dl_dict["eval"])

    if active_run is not None:
        active_run.log_metadata(dataset_id, METADATA_FILES.dataset_id, format="json")
        active_run.log_metadata(dl_cfg, METADATA_FILES.dataloader_config, format="json")

    return trainer


# -----------------------------------------------------------------------------
# Branching: a new run that continues another run's checkpoint with full state
# -----------------------------------------------------------------------------
# Trainer config fields a branch may override. Everything else stays the
# parent's: AdamW betas / weight decay are restored from the checkpointed
# optimizer (an override would silently not apply), and the rest (precision,
# seed, clipping, data iteration, ...) would change the training being continued.
BRANCH_OVERRIDABLE_FIELDS = frozenset({
    # LR schedule
    "num_steps",
    "lr",
    "lr_schedule",
    "warmup_steps",
    "min_lr_ratio",
    "decay_steps",
    # Evaluation / checkpointing / logging
    "eval_steps",
    "ckpt_steps",
    "eval_log_freq",
    "ckpt_log_freq",
    "keep_last_n",
    "best_eval_nll_tol",
    "net_log_freq",
    "sys_log_freq",
    "enable_tb",
    "enable_cuda_timer",
})


def check_branch_overrides(trainer_overrides: dict[str, Any]) -> None:
    if not isinstance(trainer_overrides, dict):
        raise TypeError(f"trainer_overrides must be a dict; got {type(trainer_overrides).__name__}")
    not_allowed = sorted(set(trainer_overrides) - BRANCH_OVERRIDABLE_FIELDS)
    if not_allowed:
        raise ValueError(
            f"branch cannot override {not_allowed}; "
            f"allowed: {sorted(BRANCH_OVERRIDABLE_FIELDS)}"
        )


def resolve_checkpoint_filename(
    ckpt_run: Run,
    *,
    ckpt_filename: str | None = None,
    ckpt_step: int | str | None = None,
) -> str:
    """
    Name of the checkpoint to load from ckpt_run: ckpt_filename as given, or
    step_<s>.pt for ckpt_step (a step index, or an LR phase name such as
    "stable_end" resolved against ckpt_run's own trainer config).

    Raises if the file does not exist, listing the checkpoints ckpt_run has.
    """
    if (ckpt_filename is None) == (ckpt_step is None):
        raise ValueError("Pass exactly one of ckpt_filename or ckpt_step.")

    if ckpt_step is not None:
        if isinstance(ckpt_step, str):
            run_cfg = TrainerConfig.from_json(
                ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.trainer_config)
            )
            ends = run_cfg.phase_ends
            if ckpt_step not in ends:
                raise ValueError(
                    f"ckpt_step={ckpt_step!r} is not a phase of the run's LR schedule "
                    f"({run_cfg.lr_schedule!r}); it has {ends or 'no named phases'}"
                )
            ckpt_step = ends[ckpt_step]
        ckpt_filename = CKPT_FILES.step_ckpt(ckpt_step)

    if not ckpt_run.artifacts_dir.checkpoint_path(ckpt_filename).exists():
        available = sorted(p.name for p in ckpt_run.artifacts_dir.checkpoints.glob("*.pt"))
        raise FileNotFoundError(
            f"Checkpoint {ckpt_filename} not found in {ckpt_run.artifacts_dir.checkpoints}. "
            f"Available: {available or 'none'}. To branch from a step, list it in the "
            "parent's ckpt_steps (those are never rotated out by keep_last_n)."
        )
    return ckpt_filename


def branch_lr_report(
    parent_cfg: TrainerConfig,
    branch_cfg: TrainerConfig,
    branch_step: int,
) -> dict[str, Any]:
    """
    Compare the branch's LR schedule with the parent's on the steps the parent
    already trained (0 .. branch_step-1). If they match, the branch is exactly the
    run you would get by training with branch_cfg from step 0; if not, its LR
    breaks away from the parent's schedule at the branch point.
    """
    def lr_at(cfg: TrainerConfig):
        lam = make_lr_lambda(
            cfg.lr_schedule, cfg.num_steps, cfg.warmup_steps, cfg.min_lr_ratio, cfg.decay_steps
        )
        return lambda k: cfg.lr * lam(k)

    parent_lr, branch_lr = lr_at(parent_cfg), lr_at(branch_cfg)
    return {
        "schedule_matches_parent": all(
            math.isclose(parent_lr(k), branch_lr(k), rel_tol=1e-12, abs_tol=0.0)
            for k in range(branch_step)
        ),
        "parent_lr_before_branch": parent_lr(branch_step - 1) if branch_step > 0 else None,
        "branch_lr_at_branch": branch_lr(branch_step),
    }


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================
class RunMethod(StrEnum):
    START = "start"
    RESUME = "resume"
    START_FROM_CHECKPOINT = "start_from_checkpoint"
    BRANCH = "branch"


@dataclass(slots=True)
class RunConfig:
    method: RunMethod
    run_name: str

    # start
    dataset_kwargs: dict[str, Any] | None = None
    dataloader_kwargs: dict[str, Any] | None = None
    gpt_hparams: dict[str, Any] | None = None
    trainer_kwargs: dict[str, Any] | None = None
    overwrite: bool = False
    ignore_if_run_exists: bool = False

    # resume / checkpoint
    ckpt_filename: str | None = None  # resume / start_from_checkpoint default to best.pt; branch has no default
    ckpt_exp_name: str | None = None  # branch: defaults to the current experiment
    ckpt_run_name: str | None = None

    # branch
    ckpt_step: int | str | None = None  # instead of ckpt_filename: step index or LR phase name -> step_<s>.pt
    trainer_overrides: dict[str, Any] | None = None  # see BRANCH_OVERRIDABLE_FIELDS

    # shared
    max_steps: int | None = None

    def __post_init__(self):
        if self.ckpt_filename is None and self.method in (
            RunMethod.RESUME,
            RunMethod.START_FROM_CHECKPOINT,
        ):
            self.ckpt_filename = CKPT_FILES.best_ckpt
        self._validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        if not isinstance(data, dict):
            raise ValueError("run config must be a dict")

        def _req(key: str):
            if key not in data:
                raise ValueError(f"missing required key: {key}")
            return data[key]

        def _opt_dict(key: str) -> dict[str, Any] | None:
            val = data.get(key)
            if val is None:
                return None
            if not isinstance(val, dict):
                raise ValueError(f"{key} must be a dict when provided")
            return val

        def _opt_str(key: str) -> str | None:
            val = data.get(key)
            if val is None:
                return None
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{key} must be a non-empty string when provided")
            return val.strip()

        def _bool(key: str, default: bool = False) -> bool:
            val = data.get(key, default)
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be a boolean")
            return val

        def _pos_int_or_none(key: str) -> int | None:
            val = data.get(key)
            if val is None:
                return None
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{key} must be a positive int or None")
            return val

        # method
        try:
            method = RunMethod(_req("method"))
        except Exception as exc:
            allowed = ", ".join(m.value for m in RunMethod)
            raise ValueError(f"method must be one of: {allowed}") from exc

        # run_name
        run_name = _req("run_name")
        if not isinstance(run_name, str) or not run_name.strip():
            raise ValueError("run_name must be a non-empty string")

        ckpt_filename = data.get("ckpt_filename")
        if ckpt_filename is not None:
            if not isinstance(ckpt_filename, str) or not ckpt_filename.strip():
                raise ValueError("ckpt_filename must be a non-empty string")

        ckpt_step = data.get("ckpt_step")
        if ckpt_step is not None:
            is_step = isinstance(ckpt_step, int) and not isinstance(ckpt_step, bool) and ckpt_step >= 0
            is_phase = isinstance(ckpt_step, str) and bool(ckpt_step.strip())
            if not (is_step or is_phase):
                raise ValueError(
                    "ckpt_step must be a step index >= 0 or an LR phase name (e.g. 'stable_end')"
                )
            if is_phase:
                ckpt_step = ckpt_step.strip()

        return cls(
            method=method,
            run_name=run_name.strip(),
            dataset_kwargs=_opt_dict("dataset_kwargs"),
            dataloader_kwargs=_opt_dict("dataloader_kwargs"),
            gpt_hparams=_opt_dict("gpt_hparams"),
            trainer_kwargs=_opt_dict("trainer_kwargs"),
            overwrite=_bool("overwrite", False),
            ignore_if_run_exists=_bool("ignore_if_run_exists", False),
            ckpt_filename=ckpt_filename,
            ckpt_exp_name=_opt_str("ckpt_exp_name"),
            ckpt_run_name=_opt_str("ckpt_run_name"),
            ckpt_step=ckpt_step,
            trainer_overrides=_opt_dict("trainer_overrides"),
            max_steps=_pos_int_or_none("max_steps"),
        )


    def _validate(self) -> None:
        required_by_method = {
            RunMethod.START: (
                "dataset_kwargs",
                "dataloader_kwargs",
                "gpt_hparams",
                "trainer_kwargs",
            ),
            RunMethod.RESUME: (
                "ckpt_filename",
            ),
            RunMethod.START_FROM_CHECKPOINT: (
                "dataset_kwargs",
                "dataloader_kwargs",
                "ckpt_exp_name",
                "ckpt_run_name",
                "ckpt_filename",
            ),
            RunMethod.BRANCH: (
                "ckpt_run_name",
            ),
        }

        if self.method not in required_by_method:
            raise ValueError(f"Unsupported method: {self.method}")

        missing = [
            field_
            for field_ in required_by_method[self.method]
            if getattr(self, field_) is None
        ]

        if missing:
            raise ValueError(
                f"{self.method.value} requires: {', '.join(missing)}"
            )

        if self.method == RunMethod.BRANCH:
            # No default checkpoint: a branch point is a deliberate choice.
            if (self.ckpt_filename is None) == (self.ckpt_step is None):
                raise ValueError(
                    "branch requires exactly one of ckpt_filename (e.g. 'step_79.pt') "
                    "or ckpt_step (e.g. 79 or 'stable_end')"
                )
            if self.trainer_overrides is not None:
                check_branch_overrides(self.trainer_overrides)
        else:
            for field_ in ("ckpt_step", "trainer_overrides"):
                if getattr(self, field_) is not None:
                    raise ValueError(f"{field_} is only used by method='branch'")


class ExperimentRunner:

    def __init__(
        self,
        *,
        exp_name: str,
        run_registry: RunRegistry,
        dataset_registry: DatasetRegistry,
    ) -> None:
        self.exp_name = exp_name
        self.run_registry = run_registry
        self.dataset_registry = dataset_registry

    # --- PRIVATE METHODS ---
    @contextmanager
    def _managed_run(self, identity: RunIdentity, **kwargs):
        """
        On main process: enters run_registry.managed_run and yields the Run.
        On worker processes: yields None with no context overhead.
        """
        if is_main_process():
            with self.run_registry.managed_run(identity, **kwargs) as run:
                yield run
        else:
            yield None

    def _skip_existing_run(self, identity: RunIdentity, ignore_if_run_exists: bool) -> bool:
        """
        True if ignore_if_run_exists is set and the run already finished, so it can be skipped.
        An unfinished run (cancelled, failed, or still marked running) raises instead: skipping it
        would leave a partial run in place, and runs that branch from it would fail or use it.
        """
        if not (ignore_if_run_exists and self.run_registry.run_exists(identity)):
            return False
        status = self.run_registry.get_run_metadata(identity).get("status")
        if status != RunStatus.SUCCEEDED:
            raise RuntimeError(
                f"Run {self.exp_name}/{identity.run_name} exists but did not finish (status {status}), "
                "so ignore_if_run_exists will not skip it. Pass overwrite=True to re-train it, "
                "resume it to continue in place, or wait if it is still training elsewhere."
            )
        if is_main_process():
            print(f"Run {self.exp_name}/{identity.run_name} already finished; skipping (ignore_if_run_exists=True).")
        return True

    def _train(
        self,
        identity: RunIdentity,
        trainer: Trainer,
        max_steps: int | None,
    ) -> None:
        _is_main = is_main_process()
        if _is_main:
            self.run_registry.set_device_name(identity, trainer.rt.device_name)

            other_data = trainer.get_runtime_info()
            other_data.update({f"start_{k}": v for k, v in trainer.state_dict().items()})
            other_data["max_steps"] = max_steps
            other_data["num_steps"] = trainer.cfg.num_steps
            other_data["accum_steps"] = trainer.cfg.accum_steps
            other_data["train_micro_batch_size"] = trainer.train_dl.batch_size
            other_data["train_global_batch_size"] = (
                trainer.cfg.accum_steps
                * trainer.train_dl.batch_size
                * other_data["world_size"]
            )

        barrier_if_distributed()
        trainer.train(max_steps=max_steps)
        barrier_if_distributed()

        if _is_main:
            other_data.update({f"end_{k}": v for k, v in trainer.state_dict().items()})
            self.run_registry.set_other_data(identity, other_data)

    # --- PUBLIC METHODS ---
    def start(
        self,
        run_name: str,
        *,
        dataset_kwargs: dict[str, Any],
        dataloader_kwargs: dict[str, Any],
        gpt_hparams: dict[str, Any],
        trainer_kwargs: dict[str, Any],
        max_steps: int | None = None,
        overwrite: bool = False,
        ignore_if_run_exists: bool = False,
    ) -> Trainer | None:

        identity = RunIdentity(self.exp_name, run_name)
        if self._skip_existing_run(identity, ignore_if_run_exists):
            return None

        dataset_id = DatasetIdentity(**dataset_kwargs)
        dl_cfg = DataLoaderConfig(**dataloader_kwargs)
        trainer_cfg = TrainerConfig(**trainer_kwargs)

        with self._managed_run(
            identity,
            resume=False,
            overwrite=overwrite,
        ) as run:
            trainer = init_trainer(
                dataset_registry=self.dataset_registry,
                dataset_id=dataset_id,
                dl_cfg=dl_cfg,
                trainer_cfg=trainer_cfg,
                gpt_hparams=gpt_hparams,
                run=run, # for rank >0 pass None since only main process creates the run
            )

            self._train(identity, trainer, max_steps)

        return trainer

    def resume(
        self,
        run_name: str,
        *,
        ckpt_filename: str = CKPT_FILES.best_ckpt,
        max_steps: int | None = None,
    ) -> Trainer:
        identity = RunIdentity(self.exp_name, run_name)
        with self._managed_run(
            identity,
            resume=True,
            overwrite=False,
        ) as active_run:
            ckpt_run = (
                active_run
                if is_main_process()
                else self.run_registry.get_run(identity, pull=False)
                # NOTE: non-main processes skip pulling artifacts
                # since main process will handle all artifact syncing
            )
            trainer = build_trainer_from_checkpoint(
                ckpt_run=ckpt_run,
                dataset_registry=self.dataset_registry,
                ckpt_filename=ckpt_filename,
                reset_state=False,
                active_run=active_run,
            )
            self._train(identity, trainer, max_steps)

        return trainer

    def start_from_checkpoint(
        self,
        run_name: str,
        *,
        dataset_kwargs: dict[str, Any],
        dataloader_kwargs: dict[str, Any],
        ckpt_exp_name: str,
        ckpt_run_name: str,
        ckpt_filename: str,
        max_steps: int | None = None,
        overwrite: bool = False,
        ignore_if_run_exists: bool = False,
    ) -> Trainer | None:
        _is_main = is_main_process()

        # Validate run existence
        identity = RunIdentity(self.exp_name, run_name)
        if self._skip_existing_run(identity, ignore_if_run_exists):
            return None

        # Validate checkpoint compatibility
        ckpt_run = self.run_registry.get_run(
            RunIdentity(ckpt_exp_name, ckpt_run_name),
            pull=_is_main
            # NOTE: non-main processes skip pulling artifacts
            # since main process will handle all artifact syncing
        )
        if _is_main:
            validate_checkpoint_compatibility(
                ckpt_run=ckpt_run,
                target_seq_len=dataloader_kwargs["seq_len"],
                target_vocab_size=get_vocab_size(dataset_kwargs["tokenizer_name"]),
            )

        barrier_if_distributed()

        # Load model weights from checkpoint, init trainer, and train.
        # Only main process manages the run; other processes just init trainer and train.
        with self._managed_run(
            identity,
            resume=False,
            overwrite=overwrite,
        ) as active_run:
            if active_run is not None: # active_run is None on non-main processes
                active_run.log_metadata(
                    {
                        "initialized_from": {
                            "exp": ckpt_exp_name,
                            "run": ckpt_run_name,
                            "ckpt": ckpt_filename,
                        }
                    },
                    "source_checkpoint.json",
                    format="json",
                )

            trainer = build_trainer_from_checkpoint_transfer(
                ckpt_run=ckpt_run,
                ckpt_filename=ckpt_filename,
                dataset_registry=self.dataset_registry,
                dataset_kwargs=dataset_kwargs,
                dataloader_kwargs=dataloader_kwargs,
                active_run=active_run,
            )
            self._train(identity, trainer, max_steps)

        return trainer

    def branch(
        self,
        run_name: str,
        *,
        ckpt_run_name: str,
        ckpt_exp_name: str | None = None,
        ckpt_filename: str | None = None,
        ckpt_step: int | str | None = None,
        trainer_overrides: dict[str, Any] | None = None,
        max_steps: int | None = None,
        overwrite: bool = False,
        ignore_if_run_exists: bool = False,
    ) -> Trainer | None:
        """
        New run that continues a checkpoint of another run with its full training
        state (weights, optimizer moments, scaler, step / sample / best-eval
        counters) and the same data stream, under the parent's trainer config plus
        trainer_overrides (LR schedule + logging fields, see BRANCH_OVERRIDABLE_FIELDS).

        With no overrides it trains exactly like resuming the parent from that
        checkpoint, into a new run. Typical use: decay branches off the stable
        phase of a trapezoidal (warmup-stable-decay) run.

        The checkpoint is ckpt_filename, or step_<s>.pt for ckpt_step (a step
        index, or an LR phase name of the parent's schedule such as "stable_end").
        ckpt_exp_name defaults to this runner's experiment.
        """
        _is_main = is_main_process()
        trainer_overrides = dict(trainer_overrides or {})
        check_branch_overrides(trainer_overrides)

        identity = RunIdentity(self.exp_name, run_name)
        parent_identity = RunIdentity(ckpt_exp_name or self.exp_name, ckpt_run_name)
        if (identity.experiment_name, identity.run_name) == (
            parent_identity.experiment_name,
            parent_identity.run_name,
        ):
            raise ValueError(
                f"Cannot branch run {parent_identity} into itself; use resume to continue it."
            )

        if self._skip_existing_run(identity, ignore_if_run_exists):
            return None

        ckpt_run = self.run_registry.get_run(
            parent_identity,
            pull=_is_main,
            # NOTE: non-main processes skip pulling artifacts
            # since main process will handle all artifact syncing
        )
        barrier_if_distributed()

        # Resolve the checkpoint and the branch config before creating the new run,
        # so a bad checkpoint / override fails without leaving an empty run behind.
        ckpt_filename = resolve_checkpoint_filename(
            ckpt_run, ckpt_filename=ckpt_filename, ckpt_step=ckpt_step
        )
        parent_cfg = TrainerConfig.from_json(
            ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.trainer_config)
        )
        branch_cfg = parent_cfg.with_overrides(trainer_overrides)
        # mmap: only the small trainer-state entry is actually read here
        resume_step = int(
            torch.load(
                str(ckpt_run.artifacts_dir.checkpoint_path(ckpt_filename)),
                map_location="cpu",
                mmap=True,
            )["trainer"]["step_idx"]
        )
        target_total = branch_cfg.num_steps if max_steps is None else max_steps
        if resume_step >= target_total:
            raise ValueError(
                f"{ckpt_filename} resumes at step {resume_step}, but this branch trains "
                f"to step {target_total}: nothing to train. Raise num_steps "
                "(trainer_overrides) or max_steps, or pick an earlier checkpoint."
            )

        with self._managed_run(
            identity,
            resume=False,
            overwrite=overwrite,
        ) as active_run:
            trainer = build_trainer_from_checkpoint(
                ckpt_run=ckpt_run,
                dataset_registry=self.dataset_registry,
                ckpt_filename=ckpt_filename,
                reset_state=False,
                active_run=active_run,
                trainer_cfg=branch_cfg,
            )
            branch_step = trainer.state.step_idx
            lr_report = branch_lr_report(parent_cfg, branch_cfg, branch_step)

            if active_run is not None:  # active_run is None on non-main processes
                # Everything resume / branch need to rebuild this run later: model +
                # trainer configs (Trainer logs these itself only from step 0), and
                # the parent's data configs (the data position is in trainer state).
                trainer.log_run_config()
                active_run.log_metadata(
                    DatasetIdentity.from_json(
                        ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.dataset_id)
                    ),
                    METADATA_FILES.dataset_id,
                    format="json",
                )
                active_run.log_metadata(
                    DataLoaderConfig.from_json(
                        ckpt_run.artifacts_dir.metadata_path(METADATA_FILES.dataloader_config)
                    ),
                    METADATA_FILES.dataloader_config,
                    format="json",
                )
                active_run.log_metadata(
                    {
                        "branched_from": {
                            "exp": parent_identity.experiment_name,
                            "run": parent_identity.run_name,
                            "ckpt": ckpt_filename,
                            "branch_step": branch_step,  # first step trained by this run
                            "trainer_overrides": trainer_overrides,
                            **lr_report,
                        }
                    },
                    "source_checkpoint.json",
                    format="json",
                )

            if _is_main:
                print(
                    f"Branching {parent_identity} @ {ckpt_filename} -> {identity}: "
                    f"training from step {branch_step}, overrides={trainer_overrides or 'none'}"
                )
                if not lr_report["schedule_matches_parent"]:
                    print(
                        "WARNING: the branch's LR schedule differs from the parent's on "
                        f"steps the parent already trained (0..{branch_step - 1}). The "
                        f"parent trained step {branch_step - 1} at lr "
                        f"{lr_report['parent_lr_before_branch']:.4g}; this branch trains "
                        f"step {branch_step} at lr {lr_report['branch_lr_at_branch']:.4g}."
                    )

            self._train(identity, trainer, max_steps)

        return trainer

    # --- MAIN ENTRYPOINT ---
    def run(self, config: RunConfig) -> Trainer | None:

        if config.method == RunMethod.START:
            return self.start(
                run_name=config.run_name,
                dataset_kwargs=config.dataset_kwargs,
                dataloader_kwargs=config.dataloader_kwargs,
                gpt_hparams=config.gpt_hparams,
                trainer_kwargs=config.trainer_kwargs,
                max_steps=config.max_steps,
                overwrite=config.overwrite,
                ignore_if_run_exists=config.ignore_if_run_exists,
            )

        if config.method == RunMethod.RESUME:
            return self.resume(
                run_name=config.run_name,
                ckpt_filename=config.ckpt_filename,
                max_steps=config.max_steps,
            )

        if config.method == RunMethod.START_FROM_CHECKPOINT:
            return self.start_from_checkpoint(
                run_name=config.run_name,
                dataset_kwargs=config.dataset_kwargs,
                dataloader_kwargs=config.dataloader_kwargs,
                ckpt_exp_name=config.ckpt_exp_name,
                ckpt_run_name=config.ckpt_run_name,
                ckpt_filename=config.ckpt_filename,
                max_steps=config.max_steps,
                overwrite=config.overwrite,
                ignore_if_run_exists=config.ignore_if_run_exists,
            )

        if config.method == RunMethod.BRANCH:
            return self.branch(
                run_name=config.run_name,
                ckpt_run_name=config.ckpt_run_name,
                ckpt_exp_name=config.ckpt_exp_name,
                ckpt_filename=config.ckpt_filename,
                ckpt_step=config.ckpt_step,
                trainer_overrides=config.trainer_overrides,
                max_steps=config.max_steps,
                overwrite=config.overwrite,
                ignore_if_run_exists=config.ignore_if_run_exists,
            )

        raise ValueError(f"Unsupported method: {config.method}")


@dataclass(slots=True)
class ExperimentConfig:
    experiment_name: str
    runs: list[RunConfig]

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if not isinstance(self.experiment_name, str) or not self.experiment_name.strip():
            raise ValueError("experiment_name must be a non-empty string")

        if not isinstance(self.runs, list) or not self.runs:
            raise ValueError("runs must be a non-empty list")

        validated_runs: list[RunConfig] = []
        for idx, run_cfg in enumerate(self.runs):
            if isinstance(run_cfg, dict):
                try:
                    run_cfg = RunConfig.from_dict(run_cfg)
                except Exception as exc:
                    raise ValueError(f"Invalid RUNS[{idx}]: {exc}") from exc
            elif not isinstance(run_cfg, RunConfig):
                raise ValueError(f"RUNS[{idx}] must be a RunConfig or dict")

            validated_runs.append(run_cfg)

        self.experiment_name = self.experiment_name.strip()
        self.runs = validated_runs

    @classmethod
    def from_module(cls, config_module: Any) -> "ExperimentConfig":
        if not hasattr(config_module, "EXPERIMENT_NAME"):
            raise ValueError("Config module must define EXPERIMENT_NAME")
        if not hasattr(config_module, "RUNS"):
            raise ValueError("Config module must define RUNS")

        return cls(
            experiment_name=config_module.EXPERIMENT_NAME,
            runs=config_module.RUNS,
        )

    @classmethod
    def load_from_file(cls, file_path: str) -> "ExperimentConfig":
        module = load_module_from_path(file_path)
        return cls.from_module(module)


# -------------------------------------------------------------------------------------
# TODO:
# -------------------------------------------------------------------------------------
class ExperimentManager:

    def delete_experiment(self, exp_name: str, confirm: bool = True) -> None:
        ...

    def delete_run(self, exp_name: str, run_name: str, confirm: bool = True) -> None:
        ...

    def get_experiment_runs(self, exp_name: str) -> pd.DataFrame:
        ...

    def list_experiments(self) -> list[str]:
        ...
