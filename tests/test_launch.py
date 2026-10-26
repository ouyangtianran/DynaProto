import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dynaproto import launch


def _args(tmp_path):
    return launch.make_parser().parse_args(
        [
            "--nproc-per-node",
            "4",
            "--master-port",
            "29601",
            "--log-dir",
            str(tmp_path / "run with spaces"),
            "--data-dir",
            str(tmp_path / "dataset with spaces"),
            "configs/dynaproto/ytvis2021.yaml",
            "train_val_samples=96",
            "final_eval_samples=210",
        ]
    )


def _complete(run_dir, step=10, max_steps=10):
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    checkpoint = run_dir / "checkpoints" / "final.ckpt"
    checkpoint.write_text("checkpoint")
    config = run_dir / "final_settings.yaml"
    config.write_text("final_eval_samples: 210\n")
    (run_dir / launch.COMPLETION_FILE).write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "config": str(config),
                "global_step": step,
                "max_steps": max_steps,
            }
        )
    )


def test_training_completes_before_isolated_final_evaluation(monkeypatch, tmp_path):
    args = _args(tmp_path)
    run_dir = Path(args.log_dir)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4,5")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "old-run")
    monkeypatch.setenv("DYNAPROTO_LOG_PATH", "stale-run")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == 1:
            assert command[2] == "torch.distributed.run"
            assert "--nproc_per_node=4" in command
            assert command[-2:] == ["train_val_samples=96", "final_eval_samples=210"]
            assert not (run_dir / launch.COMPLETION_FILE).exists()
            _complete(run_dir)
        else:
            assert command[2] == "dynaproto.eval"
            assert command[command.index("--checkpoint") + 1] == str(
                run_dir / "checkpoints" / "final.ckpt"
            )
            assert command[command.index("--config-file") + 1] == str(
                run_dir / "final_settings.yaml"
            )
            assert command[command.index("--data-dir") + 1] == args.data_dir
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "2"
            assert not any(
                key in kwargs["env"]
                for key in ("WORLD_SIZE", "RANK", "TORCHELASTIC_RUN_ID", "DYNAPROTO_LOG_PATH")
            )
            assert not any("limit_val_batches" in item for item in command)
            assert kwargs["stdout"].name == str(run_dir / "final_eval" / "output.log")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.main(args) == 0
    assert len(calls) == 2


@pytest.mark.parametrize("training_exit", [1, 2, -15])
def test_failed_or_interrupted_training_never_evaluates(monkeypatch, tmp_path, training_exit):
    args = _args(tmp_path)
    run_dir = Path(args.log_dir)
    run_dir.mkdir()
    _complete(run_dir)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert not (run_dir / launch.COMPLETION_FILE).exists()
        return SimpleNamespace(returncode=training_exit)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.main(args) == training_exit
    assert len(calls) == 1


@pytest.mark.parametrize("completion", ["missing", "incomplete", "missing_checkpoint"])
def test_success_exit_alone_cannot_trigger_final_evaluation(monkeypatch, tmp_path, completion):
    args = _args(tmp_path)
    run_dir = Path(args.log_dir)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if completion != "missing":
            _complete(run_dir, step=9 if completion == "incomplete" else 10)
        if completion == "missing_checkpoint":
            (run_dir / "checkpoints" / "final.ckpt").unlink()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        launch.main(args)
    assert len(calls) == 1


def test_final_evaluation_failure_is_reported(monkeypatch, tmp_path):
    args = _args(tmp_path)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            _complete(Path(args.log_dir))
        return SimpleNamespace(returncode=0 if len(calls) == 1 else 7)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.main(args) == 7
