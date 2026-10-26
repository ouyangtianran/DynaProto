import json
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from dynaproto import configuration
from dynaproto import eval as evaluation

ROOT = Path(__file__).resolve().parents[1]


def _config():
    return configuration.load_config(ROOT / "configs/dynaproto/ytvis2021.yaml")


def test_final_evaluation_discards_training_batch_limits():
    config = _config()
    config.final_eval_samples = 210
    config.trainer.limit_val_batches = 24
    config.trainer.devices = 4
    config.trainer.num_nodes = 2
    config.dataset.val_batch_size = 8
    config.dataset.num_val_workers = 4
    assert evaluation._prepare_evaluation(config) == 210
    assert config.dataset.val_batch_size == 1
    assert config.dataset.num_val_workers == 1
    assert config.trainer.limit_val_batches == 210
    assert config.trainer.devices == config.trainer.num_nodes == 1
    assert config.trainer.strategy == "auto"


@pytest.mark.parametrize("budget", [0, -1, True, 2.5])
def test_invalid_final_sample_budget_rejected(budget):
    config = OmegaConf.to_container(_config())
    config["final_eval_samples"] = budget
    with pytest.raises(ValueError, match="positive integer"):
        evaluation._prepare_evaluation(OmegaConf.create(config))


def test_legacy_settings_use_dataset_final_budget(tmp_path):
    legacy = OmegaConf.to_container(_config())
    legacy.pop("train_val_samples", None)
    legacy.pop("final_eval_samples", None)
    legacy["model"]["initializer"]["n_slots"] = 7
    OmegaConf.save(OmegaConf.create(legacy), tmp_path / "settings.yaml")
    args = evaluation.parser.parse_args(
        ["--log-dir", str(tmp_path), "--config", str(ROOT / "configs/dynaproto/ytvis2021.yaml")]
    )
    config = evaluation._load_evaluation_config(args, [])
    assert config.model.initializer.n_slots == 7
    assert config.final_eval_samples == 210


def test_explicit_checkpoint_wins_over_saved_warmstart(tmp_path):
    config = _config()
    config.model.load_weights = "missing-warmstart.ckpt"
    checkpoint = tmp_path / "chosen checkpoint.ckpt"
    checkpoint.write_text("checkpoint")
    args = evaluation.parser.parse_args(
        ["--log-dir", str(tmp_path), "--checkpoint", str(checkpoint)]
    )
    assert evaluation._checkpoint_path(args, config) == checkpoint


def test_actual_lightning_evaluation_uses_exactly_210_samples(monkeypatch, tmp_path):
    config = _config()
    config.final_eval_samples = 210
    config.trainer.accelerator = "cpu"
    config.trainer.precision = 32
    config.trainer.limit_val_batches = 24
    config.model.load_weights = "old-initialization.ckpt"
    config_path = tmp_path / "settings.yaml"
    configuration.save_config(config_path, config)
    checkpoint = tmp_path / "final.ckpt"
    checkpoint.write_text("mock checkpoint")
    observed = []

    class TinyModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def load_weights_from_checkpoint(self, path, module_mapping=None):
            assert path == checkpoint

        def validation_step(self, batch, batch_idx):
            observed.extend(batch["__key__"])
            self.log("val/constant", self.weight)

    class TinyData(pl.LightningDataModule):
        def val_dataloader(self):
            samples = [{"__key__": str(index), "value": torch.tensor(index)} for index in range(300)]
            return torch.utils.data.DataLoader(samples, batch_size=1, num_workers=0)

    def build_model(model_config, *args):
        assert model_config.load_weights is None
        assert not model_config.encoder.backbone.pretrained
        return TinyModel()

    monkeypatch.setattr(evaluation.models, "build", build_model)
    monkeypatch.setattr(evaluation.data, "build", lambda *args, **kwargs: TinyData())
    monkeypatch.setattr(evaluation.metrics, "build", lambda *args, **kwargs: None)
    monkeypatch.setattr(evaluation, "_setup_loggers", lambda *args: {})
    args = evaluation.parser.parse_args(
        [
            "--quiet",
            "--log-dir",
            str(tmp_path),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(tmp_path / "final_eval"),
        ]
    )
    evaluation.main(args)
    assert observed == [str(index) for index in range(210)]
    result = json.loads((tmp_path / "final_eval/results.json").read_text())
    assert result["num_samples"] == 210
    assert result["checkpoint"] == str(checkpoint)
    assert result["metrics"]["val/constant"] == 1
