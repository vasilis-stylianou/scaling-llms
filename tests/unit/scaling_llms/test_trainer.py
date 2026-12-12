import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scaling_llms.constants import CKPT_FILES, METRIC_CATS
from scaling_llms.experiments import build_trainer, load_trainer_from_checkpoint
from scaling_llms.lr_schedulers import StepLRSchedule, make_lr_lambda
from scaling_llms.models import GPTModel, GPTConfig
from scaling_llms.registries import RunArtifactsDir
from scaling_llms.utils.io import log_as_json
from scaling_llms.tracking import METRIC_SCHEMA, Run
from scaling_llms.trainer import RuntimeContext, Trainer, TrainerConfig


VOCAB_SIZE = 100
SEQ_LEN = 16
N_EMBD = 32
N_LAYER = 2
N_HEAD = 2
NUM_STEPS = 5
gpt_cfg = GPTConfig(
    vocab_size=VOCAB_SIZE,
    seq_len=SEQ_LEN,
    n_embd=N_EMBD,
    n_layer=N_LAYER,
    n_head=N_HEAD,
)


# ============================================================
# FIXTURES
# ============================================================
@pytest.fixture
def dummy_model():
    """Small model for fast testing."""
    torch.manual_seed(1234)
    return GPTModel(gpt_cfg)


@pytest.fixture
def dummy_dataloader():
    """Minimal dataloader for testing."""
    # Create dummy data: (idx, targets)
    torch.manual_seed(1234)
    batch_size = 4
    num_samples = 20

    idx = torch.randint(0, VOCAB_SIZE, (num_samples, SEQ_LEN))
    targets = torch.randint(0, VOCAB_SIZE, (num_samples, SEQ_LEN))

    dataset = TensorDataset(idx, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


@pytest.fixture
def minimal_trainer_config():
    """Minimal valid TrainerConfig for CPU training."""
    return TrainerConfig(
        num_steps=NUM_STEPS,
        lr=1e-3,
        device="cpu",
    )


@pytest.fixture
def extended_trainer_config():
    """TrainerConfig with logging/scheduler features enabled."""
    return TrainerConfig(
        num_steps=NUM_STEPS,
        lr=1e-3,
        device="cpu",
        eval_log_freq=1,
        ckpt_log_freq=1,
        lr_schedule="linear",
        warmup_steps=1,
        min_lr_ratio=0.1,
    )


@pytest.fixture
def tmp_run(tmp_path: Path):
    run_root = tmp_path / "test_run"
    run_artifacts_dir = RunArtifactsDir(run_root)
    run_artifacts_dir.ensure_dirs(exist_ok=False)

    run = Run(run_artifacts_dir)
    run.start(resume=False)
    try:
        yield run
    finally:
        try:
            run.close()
        except Exception:
            pass


@pytest.fixture
def trainer(minimal_trainer_config, dummy_model, dummy_dataloader, tmp_run):
    """Create a default Trainer instance for tests."""
    return build_trainer(
        cfg=minimal_trainer_config,
        raw_model=dummy_model,
        train_dl=dummy_dataloader,
        eval_dl=None,
        run=tmp_run,
    )


@pytest.fixture
def extended_trainer(extended_trainer_config, dummy_model, dummy_dataloader, tmp_run):
    """Trainer with eval, checkpointing, and LR scheduling enabled."""
    return build_trainer(
        cfg=extended_trainer_config,
        raw_model=dummy_model,
        train_dl=dummy_dataloader,
        eval_dl=dummy_dataloader,
        run=tmp_run,
    )


# ============================================================
# TESTS FOR TRAINERCONFIG
# ============================================================
def test_trainer_config_init():
    """Test TrainerConfig initializes with required parameters."""
    cfg = TrainerConfig(num_steps=100, lr=3e-4)

    # Check required params
    assert cfg.num_steps == 100
    assert cfg.lr == 3e-4

    # Check defaults are set
    assert cfg.beta1 == 0.9
    assert cfg.beta2 == 0.95
    assert cfg.weight_decay == 0.1
    assert cfg.accum_steps == 1

    # Device / precision are the *requested* values; RuntimeContext resolves them
    assert cfg.device == "auto"
    assert cfg.precision == "bf16"

    # Check post_init normalization ran
    assert cfg.eval_steps == []
    assert cfg.ckpt_steps == []


def test_trainer_config_device_cpu():
    """Test CPU device configuration (resolved by RuntimeContext)."""
    cfg = TrainerConfig(num_steps=10, lr=1e-3, device="cpu")
    rt = RuntimeContext.from_config(cfg)

    assert rt.device == "cpu"
    assert rt.precision == "fp32", "CPU should force FP32"
    assert rt.device_name == "cpu"
    assert rt.fused_adamw is False
    assert rt.use_compile is False

    # The config keeps the requested values
    assert cfg.device == "cpu"
    assert cfg.precision == "bf16"


def test_trainer_config_lr_scheduler_validation():
    """Test learning rate scheduler validation."""
    # Valid schedules
    for schedule in ["none", "cosine", "linear"]:
        cfg = TrainerConfig(num_steps=100, lr=1e-3, lr_schedule=schedule)
        assert cfg.lr_schedule == schedule

    cfg = TrainerConfig(num_steps=100, lr=1e-3, lr_schedule="trapezoidal", decay_steps=20)
    assert cfg.lr_schedule == "trapezoidal"

    # None means "none" (constant LR)
    assert TrainerConfig(num_steps=100, lr=1e-3, lr_schedule=None).lr_schedule == "none"

    # Invalid schedule
    with pytest.raises(ValueError, match="must be one of"):
        TrainerConfig(num_steps=100, lr=1e-3, lr_schedule="invalid")

    # Trapezoidal needs decay_steps
    with pytest.raises(ValueError, match="decay_steps must be set"):
        TrainerConfig(num_steps=100, lr=1e-3, lr_schedule="trapezoidal")


def test_trainer_config_validation_errors():
    """Test TrainerConfig raises errors for invalid parameters."""
    # num_steps must be > 0
    with pytest.raises(ValueError, match="num_steps must be > 0"):
        TrainerConfig(num_steps=0, lr=1e-3)

    # lr must be > 0
    with pytest.raises(ValueError, match="lr must be > 0"):
        TrainerConfig(num_steps=10, lr=0)

    # warmup_steps must be >= 0
    with pytest.raises(ValueError, match="warmup_steps must be >= 0"):
        TrainerConfig(num_steps=100, lr=1e-3, warmup_steps=-1)

    # warmup_steps must be <= num_steps
    with pytest.raises(ValueError, match="warmup_steps must be <= num_steps"):
        TrainerConfig(num_steps=100, lr=1e-3, warmup_steps=200)

    # min_lr_ratio must be in [0,1]
    with pytest.raises(ValueError, match="min_lr_ratio must be in"):
        TrainerConfig(num_steps=100, lr=1e-3, min_lr_ratio=1.5)


def test_trainer_config_json_roundtrip(tmp_path):
    """Test TrainerConfig can be saved and loaded from JSON."""
    # Create a config with non-default values
    original_cfg = TrainerConfig(
        num_steps=500,
        lr=5e-4,
        beta1=0.85,
        beta2=0.99,
        weight_decay=0.05,
        precision="bf16",
        grad_clip_norm=0.5,
        device="cpu",
        lr_schedule="cosine",
        warmup_steps=50,
        min_lr_ratio=0.1,
        enable_tb=True,
        net_log_freq=25,
        sys_log_freq=50,
        eval_log_freq=100,
        ckpt_log_freq=200,
        eval_steps=[10, "warmup_end"],
        ckpt_steps=[100],
        enable_cuda_timer=True,
    )

    # Save to JSON
    json_path = tmp_path / "trainer_config.json"
    log_as_json(original_cfg, json_path)

    assert json_path.exists(), "JSON file should be created"

    # accum_steps is derived at runtime, so it is not serialized
    assert "accum_steps" not in original_cfg.to_json()

    # Load from JSON
    loaded_cfg = TrainerConfig.from_json(json_path)

    # Check all fields match
    assert loaded_cfg == original_cfg


def test_iter_mode_single_batch(dummy_model, dummy_dataloader):
    """`single-batch` mode should always return the same batch from the iterator."""
    cfg = TrainerConfig(num_steps=1, lr=1e-3, device="cpu", iter_mode="single-batch")
    trainer = build_trainer(cfg=cfg, raw_model=dummy_model, train_dl=dummy_dataloader, eval_dl=None, run=None)

    b1 = next(trainer.step_runner.train_iter)
    b2 = next(trainer.step_runner.train_iter)

    assert torch.equal(b1[0], b2[0])
    assert torch.equal(b1[1], b2[1])


def test_iter_mode_infinite(dummy_model, dummy_dataloader):
    """`infinite` mode should cycle through batches (consecutive yields differ)."""
    cfg = TrainerConfig(num_steps=2, lr=1e-3, device="cpu", iter_mode="infinite")
    trainer = build_trainer(cfg=cfg, raw_model=dummy_model, train_dl=dummy_dataloader, eval_dl=None, run=None)

    b1 = next(trainer.step_runner.train_iter)
    b2 = next(trainer.step_runner.train_iter)

    # With the dummy_dataloader (batch_size=4, num_samples=20) consecutive
    # batches should typically differ when iter_mode="infinite".
    assert not (torch.equal(b1[0], b2[0]) and torch.equal(b1[1], b2[1]))


# ============================================================
# TESTS FOR TRAINER INITIALIZATION
# ============================================================
def test_trainer_init_state(minimal_trainer_config, dummy_model, dummy_dataloader, tmp_run, trainer):

    assert isinstance(trainer, Trainer)
    assert trainer.cfg is minimal_trainer_config
    assert trainer.raw_model is dummy_model
    assert trainer.model is dummy_model  # not wrapped: no DDP, no compile
    assert trainer.train_dl is dummy_dataloader
    assert trainer.eval_dl is None
    assert trainer.run is tmp_run
    assert trainer.device == "cpu"
    assert trainer.rt.device == "cpu"

    assert trainer.step_runner.train_iter is not None
    assert hasattr(trainer.step_runner.train_iter, "__next__")

    assert trainer.scaler is not None
    assert not trainer.scaler.is_enabled()  # fp32 on CPU
    assert isinstance(trainer.optimizer, torch.optim.AdamW)
    assert isinstance(trainer.lr_schedule, StepLRSchedule)
    assert trainer.ckpt_coord is not None
    assert trainer.reporter.logger is not None
    assert trainer.reporter.logger.name == "Trainer"

    assert trainer.state.step_idx == 0
    assert trainer.state.tokens_seen_total == 0
    assert trainer.timers.wall is not None
    assert trainer.timers.cuda is None


def test_trainer_train_resume_logic(trainer):

    # Train for NUM_STEPS
    trainer.train()
    curr_step_idx = trainer.state.step_idx
    assert curr_step_idx == NUM_STEPS
    assert trainer.state.tokens_seen_total > 0

    # Resume training for another (max_steps - NUM_STEPS)
    # CASE 1: max_steps <= NUM_STEPS
    with pytest.raises(ValueError, match="Training already complete"):
        trainer.train(max_steps=NUM_STEPS)

    # CASE 2: max_steps > NUM_STEPS
    max_steps = 2 * NUM_STEPS - 1
    trainer.train(max_steps)
    assert (trainer.state.step_idx - curr_step_idx) == (max_steps - NUM_STEPS)


def test_trainer_checkpoint_roundtrip(tmp_run, trainer):

    # train() logs the model + trainer configs that a checkpoint load rebuilds from
    trainer.train()

    ckpt_path = trainer.save_checkpoint("roundtrip.pt")
    assert ckpt_path.exists()

    resumed = load_trainer_from_checkpoint(tmp_run, "roundtrip.pt")

    assert resumed.cfg == trainer.cfg
    assert resumed.state.step_idx == trainer.state.step_idx
    assert resumed.state.tokens_seen_total == trainer.state.tokens_seen_total
    assert resumed.state.consumed_samples == trainer.state.consumed_samples

    for p1, p2 in zip(trainer.raw_model.parameters(), resumed.raw_model.parameters()):
        assert torch.allclose(p1, p2)

    # Optimizer moments are restored too
    orig_opt_state = trainer.optimizer.state_dict()["state"]
    resumed_opt_state = resumed.optimizer.state_dict()["state"]
    assert orig_opt_state.keys() == resumed_opt_state.keys()
    for param_idx, s1 in orig_opt_state.items():
        s2 = resumed_opt_state[param_idx]
        assert torch.allclose(s1["exp_avg"], s2["exp_avg"])
        assert torch.allclose(s1["exp_avg_sq"], s2["exp_avg_sq"])


def test_trainer_state_dict_roundtrip(minimal_trainer_config, dummy_model, dummy_dataloader, tmp_run):
    trainer = build_trainer(
        cfg=minimal_trainer_config,
        raw_model=dummy_model,
        train_dl=dummy_dataloader,
        eval_dl=None,
        run=tmp_run,
    )

    trainer.state.step_idx = 7
    trainer.state.tokens_seen_total = 1234
    trainer.state.consumed_samples = 56
    trainer.state.update_best(eval_nll=2.5, step_idx=6)

    state = trainer.state_dict()
    new_trainer = build_trainer(
        cfg=minimal_trainer_config,
        raw_model=dummy_model,
        train_dl=dummy_dataloader,
        eval_dl=None,
        run=tmp_run,
    )
    new_trainer.load_state_dict(state)

    assert new_trainer.state.step_idx == 7
    assert new_trainer.state.tokens_seen_total == 1234
    assert new_trainer.state.consumed_samples == 56
    assert new_trainer.state.best_eval_nll == 2.5
    assert new_trainer.state.best_step_idx == 6


def test_trainer_eval_logging_creates_metrics(extended_trainer):
    trainer = extended_trainer

    trainer.train(max_steps=2)

    eval_metrics_path = trainer.run.metrics_dir / f"{METRIC_CATS.eval}.jsonl"
    assert eval_metrics_path.exists()
    assert eval_metrics_path.read_text().strip() != ""


def test_trainer_pushes_metrics_after_each_eval(extended_trainer):
    """Each eval uploads metrics/ once, after that eval's rows are on disk."""
    trainer = extended_trainer  # eval_log_freq=1: evals after steps 0 and 1
    eval_path = trainer.run.metrics_dir / f"{METRIC_CATS.eval}.jsonl"
    last_eval_step_at_push = []

    def fake_push():
        rows = [json.loads(line) for line in eval_path.read_text().splitlines()]
        last_eval_step_at_push.append(max(r[METRIC_SCHEMA.step] for r in rows))

    trainer.run.set_metrics_push_fn(fake_push)
    trainer.train(max_steps=2)

    assert last_eval_step_at_push == [0, 1]


def test_trainer_without_eval_never_pushes_metrics(trainer):
    pushes = []
    trainer.run.set_metrics_push_fn(lambda: pushes.append(1))
    trainer.train(max_steps=2)
    assert pushes == []


def test_trainer_checkpointing_writes_files(extended_trainer):
    trainer = extended_trainer

    trainer.train(max_steps=2) # ckpt_log_freq = 1

    ckpt_dir = trainer.run.checkpoints_dir
    assert (ckpt_dir / CKPT_FILES.last_ckpt).exists()
    assert (ckpt_dir / CKPT_FILES.best_ckpt).exists()

    # Cadence checkpoints are never written at step 0
    assert (ckpt_dir / CKPT_FILES.step_ckpt(1)).exists()
    assert not (ckpt_dir / CKPT_FILES.step_ckpt(0)).exists()


def test_trainer_lr_scheduler_updates_lr(extended_trainer):
    trainer = extended_trainer
    cfg = trainer.cfg

    start_lr = trainer.optimizer.param_groups[0]["lr"]
    trainer.train(max_steps=3)
    end_lr = trainer.optimizer.param_groups[0]["lr"]

    assert end_lr != start_lr

    # The LR of the last step trained (step 2) is a pure function of the step
    lr_lambda = make_lr_lambda(
        cfg.lr_schedule, cfg.num_steps, cfg.warmup_steps, cfg.min_lr_ratio, cfg.decay_steps
    )
    assert end_lr == pytest.approx(cfg.lr * lr_lambda(2))
