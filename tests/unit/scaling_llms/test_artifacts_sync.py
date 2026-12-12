import subprocess
from pathlib import Path

import pytest

import scaling_llms.registries.core.artifacts_sync as artifacts_sync
from scaling_llms.registries.core.artifacts_sync import RCloneArtifactsSyncHooks
from scaling_llms.registries.runs.artifacts import RunArtifacts


@pytest.fixture
def hooks(monkeypatch, tmp_path: Path):
    """rclone hooks whose commands are recorded; `lsjson` answers with hooks.listing."""
    monkeypatch.setattr(artifacts_sync.shutil, "which", lambda exe: f"/usr/bin/{exe}")
    h = RCloneArtifactsSyncHooks(local_artifacts_root=tmp_path, remote_rclone_name="r2",
                                 remote_artifacts_root="bucket/runs")
    h.listing, h.commands = "[\n]", []

    def fake_run(command, **kwargs):
        h.commands.append(command)
        stdout = h.listing if command[1] == "lsjson" else ""
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(artifacts_sync.subprocess, "run", fake_run)
    return h


def test_remote_exists_treats_empty_listing_as_missing(hooks):
    """Bucket remotes list a missing path as [] with exit code 0."""
    assert not hooks._remote_exists("r2:bucket/runs/exp/missing")
    hooks.listing = '[{"Path":"metrics","IsDir":true}]'
    assert hooks._remote_exists("r2:bucket/runs/exp/run")


def test_pull_of_never_pushed_run_keeps_local_files(hooks, tmp_path: Path):
    """A run that never pushed (e.g. cancelled) must not be synced over with nothing."""
    ckpt = tmp_path / "exp" / "run" / "checkpoints" / "step_9.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights")

    hooks.pull_remote_to_local("exp/run")

    assert ckpt.read_bytes() == b"weights"
    assert [c[1] for c in hooks.commands] == ["lsjson"]  # no `rclone sync`


def test_push_metrics_uploads_only_the_metrics_folder(hooks, tmp_path: Path):
    artifacts = RunArtifacts(root=tmp_path, sync_hooks=hooks)
    run_dir = artifacts.make_new_dir("exp")
    rel = artifacts.get_relative_path(run_dir.root).as_posix()

    artifacts.push_metrics(run_dir)

    (command,) = hooks.commands
    assert command[1:4] == ["copy", str(run_dir.metrics), f"r2:bucket/runs/{rel}/metrics"]


def test_copy_update_pull_keeps_local_files_missing_remotely(hooks, tmp_path: Path):
    """A run with only metrics/ in R2 (mid-run upload) must not lose its local checkpoints."""
    hooks.pull_mode, hooks.pull_args = "copy", ["--update"]
    hooks.listing = '[{"Path":"metrics","IsDir":true}]'

    hooks.pull_remote_to_local("exp/run")

    pull = hooks.commands[-1]
    assert pull[1:4] == ["copy", "r2:bucket/runs/exp/run", str(tmp_path / "exp" / "run")]
    assert "--update" in pull
