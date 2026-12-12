import pytest

import os

from scaling_llms.experiments import ExperimentRunner
from scaling_llms.constants import CKPT_FILES, METADATA_FILES, METRIC_CATS
from scaling_llms.registries import (
    DatasetRegistry, 
    RunRegistry
)
from scaling_llms.trainer import Trainer


EXPERIMENT_NAME = "experiment_test_experiments"
RUN_NAME = "run_test_experiments"


# ============================================================
# FIXTURES
# ============================================================
@pytest.fixture
def database_url() -> str:
    value = os.getenv("DATABASE_URL")
    if not value:
        pytest.skip("DATABASE_URL is required for registry tracking tests")
    return value


@pytest.fixture
def exp(run_registry: RunRegistry, dataset_registry: DatasetRegistry) -> ExperimentRunner:
    runner = ExperimentRunner(
        exp_name=EXPERIMENT_NAME,
        run_registry=run_registry,
        dataset_registry=dataset_registry,
    )
    return runner


@pytest.fixture
def dataset_kwargs():
    return dict(
        dataset_name="glue",
        dataset_config="sst2",
        train_split="train[:10%]",
        eval_split="test[:10%]",
        tokenizer_name="gpt2_tiktoken",
        text_field="sentence",
    )


@pytest.fixture
def dataloader_kwargs():
    return dict(
        seq_len=16,
        train_batch_size=8,
        train_global_batch_size=16,  # 2 accumulation steps on a single process
        eval_batch_size=8,
        start_sample_idx=0,
        seed=42,
    )


@pytest.fixture
def gpt_hparams():
    return dict(
        n_embd=32,
        n_layer=1,
        n_head=2,
    )


@pytest.fixture
def trainer_kwargs():
    return dict(
        num_steps=3,
        lr=3e-4,
        lr_schedule="linear",
        enable_tb=True, 
        net_log_freq=2,
        sys_log_freq=2,
        eval_log_freq=2,
        ckpt_log_freq=2
    )

# ============================================================
# TESTS
# ============================================================
def test_experiment_runner_start(exp, dataset_kwargs, dataloader_kwargs, gpt_hparams, trainer_kwargs):

    trainer = exp.start(
        run_name=RUN_NAME,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
        gpt_hparams=gpt_hparams,
        trainer_kwargs=trainer_kwargs,
    )
    assert isinstance(trainer, Trainer)
    assert trainer.state.step_idx == trainer_kwargs["num_steps"]

    # accum_steps is derived from global batch / (micro batch * world_size)
    assert trainer.cfg.accum_steps == (
        dataloader_kwargs["train_global_batch_size"] // dataloader_kwargs["train_batch_size"]
    )

    runs_df = exp.run_registry.get_runs_as_df(EXPERIMENT_NAME)
    row = runs_df.query(f"run_name == '{RUN_NAME}'").iloc[0]
    assert row.device_name == trainer.rt.device_name

    # Check that the expected metadata and checkpoint files have been created in the run directory
    run = trainer.run
    assert run is not None
    assert run.root.exists()

    run.start(resume=True)
    # Metadata
    for filename in METADATA_FILES.as_list():
        if filename == METADATA_FILES.data_log:
            continue
        if filename.endswith(".json") or filename.endswith("log"):
            file_path = run.artifacts_dir.metadata_path(filename)
            assert file_path.exists(), f"Expected metadata file {filename} to be logged"
        else:
            raise ValueError(f"Unexpected file name {filename} in METADATA_FILES")

    # Checkpoints
    for filename in CKPT_FILES.as_list():
        if filename.endswith(".pt"):
            file_path = run.artifacts_dir.checkpoint_path(filename)
            assert file_path.exists(), f"Expected checkpoint file {filename} to be saved"
        else:
            raise ValueError(f"Unexpected file name {filename} in CKPT_FILES")

    # Metrics
    for cat in METRIC_CATS.as_list():
        metric_path = run.artifacts_dir.metric_path(cat)
        assert metric_path.exists() and metric_path.is_file(), f"Expected metric file for category {cat} to be created"

    # TensorBoard logs
    tb_dir = run.tb_dir
    assert tb_dir.exists() and tb_dir.is_dir(), "TensorBoard log directory does not exist"
    assert any(tb_dir.iterdir()), "TensorBoard log directory is empty"

    run.close()


def test_experiment_runner_resume(exp, dataset_kwargs, dataloader_kwargs, gpt_hparams, trainer_kwargs):
    trainer = exp.start(
        run_name=RUN_NAME,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
        gpt_hparams=gpt_hparams,
        trainer_kwargs=trainer_kwargs,
    )

    # Now attempt to resume the same run from checkpoints
    # Case 1: Attempt to resume from last checkpoint
    # With max_steps not provided, should fail since training is already complete
    with pytest.raises(ValueError, match=r"Training already complete or beyond target"):
        exp.resume(run_name=RUN_NAME, ckpt_filename=CKPT_FILES.last_ckpt)

    # Case 2: Resume from best checkpoint with explicit max_steps.
    # Checkpoints should load and training should resume from the next step after the checkpoint
    resumed = exp.resume(
        run_name=RUN_NAME,
        ckpt_filename=CKPT_FILES.best_ckpt,
        max_steps=trainer_kwargs["num_steps"] + 1,
    )
    assert resumed.state.step_idx == trainer_kwargs["num_steps"] + 1

    # Case 3: Now attempt to resume from last checkpoint but allow additional steps so it doesn't error out
    num_resume_steps = 2
    trainer_resumed = exp.resume(run_name=RUN_NAME, ckpt_filename=CKPT_FILES.last_ckpt, max_steps=trainer_kwargs["num_steps"] + num_resume_steps)
    assert trainer_resumed.state.step_idx - trainer.state.step_idx == num_resume_steps

   
def test_experiment_runner_start_from_checkpoint(exp, dataset_kwargs, dataloader_kwargs, gpt_hparams, trainer_kwargs):
    _ = exp.start(
        run_name=RUN_NAME,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
        gpt_hparams=gpt_hparams,
        trainer_kwargs=trainer_kwargs,
    )

    # Now attempt to start a new run initialized from the best checkpoint of the previous run
    num_steps = 5
    trainer2 = exp.start_from_checkpoint(
        run_name="new_run",
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
        ckpt_exp_name=EXPERIMENT_NAME,
        ckpt_run_name=RUN_NAME,
        ckpt_filename=CKPT_FILES.best_ckpt,
        max_steps=num_steps
    )
    assert trainer2.state.step_idx == num_steps, "Trainer initialized from checkpoint did not reset step index correctly"

    # Now attempt to start a new run initialized from the same checkpoint 
    # but with a different sequence length which should raise an error
    bad_dl_kwargs = {**dataloader_kwargs, "seq_len": dataloader_kwargs["seq_len"] // 2}
    with pytest.raises(ValueError, match=r"Sequence length mismatch between old run"):
        exp.start_from_checkpoint(
            run_name="new_run_2",
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=bad_dl_kwargs,
            ckpt_exp_name=EXPERIMENT_NAME,
            ckpt_run_name=RUN_NAME,
            ckpt_filename=CKPT_FILES.best_ckpt,
        )

def test_init_trainer_seeds_model_init(monkeypatch, dataloader_kwargs, gpt_hparams):
    """The model's initial weights depend only on TrainerConfig.seed, not on the global RNG state."""
    import torch

    import scaling_llms.experiments as experiments
    from scaling_llms.data import DataLoaderConfig
    from scaling_llms.trainer import TrainerConfig

    vocab_size = 64
    monkeypatch.setattr(
        experiments,
        "get_dataloaders",
        lambda **kwargs: {"train": None, "eval": None, "info": {"vocab_size": vocab_size}},
    )

    def initial_weights(seed: int) -> dict[str, torch.Tensor]:
        torch.manual_seed(torch.seed())  # scramble the global RNG between builds
        trainer = experiments.init_trainer(
            dataset_registry=None,
            dataset_id=None,
            dl_cfg=DataLoaderConfig(**dataloader_kwargs),
            trainer_cfg=TrainerConfig(num_steps=1, device="cpu", seed=seed),
            gpt_hparams=gpt_hparams,
        )
        return {k: v.detach().clone() for k, v in trainer.raw_model.state_dict().items()}

    first, second, other_seed = initial_weights(0), initial_weights(0), initial_weights(1)
    assert all(torch.equal(first[k], second[k]) for k in first)
    assert any(not torch.equal(first[k], other_seed[k]) for k in first)


def test_ignore_if_run_exists_skips_only_finished_runs():
    """A cancelled/failed run is not silently skipped: branches from it would find no checkpoints."""
    from types import SimpleNamespace

    status = {"done": "SUCCEEDED", "cancelled": "CANCELLED", "failed": "FAILED"}
    registry = SimpleNamespace(
        run_exists=lambda identity: identity.run_name in status,
        get_run_metadata=lambda identity: {"status": status[identity.run_name]},
    )
    runner = ExperimentRunner(exp_name="exp", run_registry=registry, dataset_registry=None)
    start_kwargs = dict(dataset_kwargs={}, dataloader_kwargs={}, gpt_hparams={}, trainer_kwargs={},
                        ignore_if_run_exists=True)

    assert runner.start("done", **start_kwargs) is None
    assert runner.branch("done", ckpt_run_name="parent", ignore_if_run_exists=True) is None
    for run_name in ("cancelled", "failed"):
        with pytest.raises(RuntimeError, match=status[run_name]):
            runner.start(run_name, **start_kwargs)
        with pytest.raises(RuntimeError, match=status[run_name]):
            runner.branch(run_name, ckpt_run_name="parent", ignore_if_run_exists=True)
