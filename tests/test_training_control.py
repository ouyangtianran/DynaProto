import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from dynaproto import train


@pytest.mark.parametrize(
    "world_size,batch_size,expected", [(4, 1, 24), (1, 8, 12), (2, 4, 12), (1, 1, 96)]
)
def test_validation_budget_counts_global_samples(world_size, batch_size, expected):
    assert train._validation_batch_limit(96, world_size, batch_size) == expected


@pytest.mark.parametrize("num_samples", [0, -1, 95, 1.5, True])
def test_validation_budget_rejects_inexact_counts(num_samples):
    with pytest.raises(ValueError):
        train._validation_batch_limit(num_samples, world_size=4, batch_size=1)


def test_budget_changes_runtime_limit_only_and_removes_stale_completion(tmp_path):
    marker = tmp_path / train.COMPLETION_FILE
    marker.write_text("stale")
    trainer = SimpleNamespace(
        is_global_zero=True,
        strategy=SimpleNamespace(barrier=Mock()),
        world_size=4,
        datamodule=SimpleNamespace(val_batch_size=1, val_size=300),
        limit_val_batches=1.0,
    )
    train.TrainingControlCallback(96, tmp_path).on_fit_start(trainer, None)
    assert trainer.limit_val_batches == 24
    assert not marker.exists()
    trainer.strategy.barrier.assert_called_once()


def test_validation_check_uses_budget_instead_of_dataset_size():
    args = SimpleNamespace(dry=True, check_validation=True, timeout=None)
    config = OmegaConf.create({"train_val_samples": 96, "trainer": {}})
    callbacks = train._setup_callbacks(args, config, None, SimpleNamespace(val_size=300))
    assert callbacks["check_validation"].num_expected_val_samples == 96


def test_conflicting_validation_limit_is_rejected():
    config = OmegaConf.create({"train_val_samples": 96, "trainer": {"limit_val_batches": 12}})
    with pytest.raises(ValueError, match="instead of"):
        train._setup_callbacks(SimpleNamespace(), config, None)


@pytest.mark.parametrize(
    "changes,timer,expected",
    [
        ({"global_step": 2}, None, train.RESULT_INCOMPLETE),
        ({"interrupted": True}, None, train.RESULT_INCOMPLETE),
        ({"fast_dev_run": True}, None, train.RESULT_INCOMPLETE),
        ({}, SimpleNamespace(time_remaining=lambda: 0), train.RESULT_TIMEOUT),
    ],
)
def test_incomplete_training_does_not_publish_checkpoint(tmp_path, changes, timer, expected):
    trainer = SimpleNamespace(
        global_step=3,
        max_steps=3,
        interrupted=False,
        fast_dev_run=False,
        save_checkpoint=Mock(),
    )
    for name, value in changes.items():
        setattr(trainer, name, value)
    assert train._finalize_training(trainer, OmegaConf.create({}), tmp_path, timer) == expected
    trainer.save_checkpoint.assert_not_called()
    assert not list(tmp_path.iterdir())


class TinyData(pl.LightningDataModule):
    batch_size = 1
    val_batch_size = 1
    val_size = 8

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.arange(8, dtype=torch.float32).reshape(-1, 1)))

    def val_dataloader(self):
        return DataLoader(TensorDataset(torch.arange(8, dtype=torch.float32).reshape(-1, 1)))


class TinyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.validation_examples = 0

    def training_step(self, batch, batch_idx):
        return self.linear(batch[0]).square().mean()

    def validation_step(self, batch, batch_idx):
        self.validation_examples += len(batch[0])

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def test_lightning_budget_and_final_checkpoint_at_last_step(tmp_path):
    config = OmegaConf.create(
        {
            "train_val_samples": 4,
            "final_eval_samples": 8,
            "trainer": {"max_steps": 3},
        }
    )
    model = TinyModel()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=3,
        max_epochs=-1,
        val_check_interval=2,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        callbacks=[train.TrainingControlCallback(4, tmp_path)],
    )
    trainer.fit(model, datamodule=TinyData())
    assert model.validation_examples == 4
    assert trainer.limit_val_batches == 4
    assert "limit_val_batches" not in config.trainer
    assert train._finalize_training(trainer, config, tmp_path) == train.RESULT_FINISHED
    completion = json.loads((tmp_path / train.COMPLETION_FILE).read_text())
    checkpoint = torch.load(completion["checkpoint"], map_location="cpu")
    assert completion["global_step"] == completion["max_steps"] == 3
    assert checkpoint["global_step"] == 3
    assert len(checkpoint["optimizer_states"][0]["state"]) == 2
    assert checkpoint["lr_schedulers"][0]["last_epoch"] == 3
    saved_config = OmegaConf.load(completion["config"])
    assert saved_config == config
    assert "limit_val_batches" not in saved_config.trainer


def test_distributed_final_checkpoint_and_global_budget(tmp_path):
    worker = tmp_path / "distributed_training.py"
    worker.write_text(
        textwrap.dedent(
            """
            import json
            import sys
            from pathlib import Path

            import pytorch_lightning as pl
            from omegaconf import OmegaConf

            from dynaproto import train
            from tests.test_training_control import TinyData, TinyModel

            output = Path(sys.argv[1])
            model = TinyModel()
            trainer = pl.Trainer(
                accelerator="cpu", devices=2, strategy="ddp_find_unused_parameters_false",
                max_steps=3, max_epochs=-1, val_check_interval=2,
                check_val_every_n_epoch=None, num_sanity_val_steps=0,
                logger=False, enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, default_root_dir=output,
                callbacks=[train.TrainingControlCallback(4, output)],
            )
            trainer.fit(model, datamodule=TinyData())
            assert trainer.world_size == 2
            assert trainer.limit_val_batches == 2
            assert model.validation_examples == 2
            config = OmegaConf.create({"train_val_samples": 4, "trainer": {"max_steps": 3}})
            result = train._finalize_training(trainer, config, output)
            assert result == train.RESULT_FINISHED
            completion = json.loads((output / train.COMPLETION_FILE).read_text())
            assert completion["global_step"] == 3
            """
        )
    )
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(worker),
            str(tmp_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = torch.load(tmp_path / "checkpoints" / "final.ckpt", map_location="cpu")
    assert checkpoint["global_step"] == 3
    assert len(checkpoint["optimizer_states"][0]["state"]) == 2
