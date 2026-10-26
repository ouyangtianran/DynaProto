from pathlib import Path

import pytest
import torch

from dynaproto import configuration, models


def test_resolver_eval():
    # Version with full lambda function specification
    fn = "lambda x, y: x + y"
    assert configuration.resolver_eval(fn, 1, 2) == 3

    # Version without lambda prefix
    fn = "x, y, z: x + y + z"
    assert configuration.resolver_eval(fn, 1, 2, 3) == 6

    # Version with auto arguments
    fn = "a + b + c + d"
    assert configuration.resolver_eval(fn, 1, 2, 3, 4) == 10


@pytest.mark.parametrize("name", ["movi_c", "movi_e"])
def test_movi_configs_build_offline(name):
    project_root = Path(__file__).resolve().parents[1]
    config = configuration.load_config(project_root / "configs" / "dynaproto" / f"{name}.yaml")
    config.model.encoder.backbone.pretrained = False
    config.model.encoder.backbone.checkpoint_path = None
    config.model.visualize = False
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = models.build(config.model, config.optimizer)
        assert model.use_slot_gating == bool(config.model.slot_gating.get("enable", False))
        assert set(model.loss_fns) == {"loss_featrec", "loss_ss"}
        assert type(model.loss_fns["loss_ss"]).__name__ == "Slot_Proto_Contrastive_Loss_Gate_1"
        assert model.configure_optimizers()["optimizer"].param_groups
    finally:
        torch.set_num_threads(previous_threads)
