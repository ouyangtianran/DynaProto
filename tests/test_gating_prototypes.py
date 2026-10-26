import math

import torch

from dynaproto.gate_slot import build_slot_gate
from dynaproto.losses import Slot_Proto_Contrastive_Loss_Gate_1


def prototype_loss():
    return Slot_Proto_Contrastive_Loss_Gate_1(
        pred_key="processor.state_raw",
        target_key="processor.gates",
        video_inputs=True,
        patch_inputs=False,
        keep_input_dim=True,
    )


def test_identical_prototypes_from_different_videos_compete():
    slots = torch.ones(2, 1, 1, 4)
    gates = torch.ones(2, 1, 1)
    loss = prototype_loss()(slots, gates)
    torch.testing.assert_close(loss, torch.tensor(math.log(2)), rtol=0, atol=1e-6)


def test_inactive_slots_do_not_change_loss_or_receive_gradients():
    slots = torch.tensor(
        [[[[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]], [[[0.6, 0.8], [0.0, 0.0], [0.0, 0.0]]]]
    )
    gates = torch.tensor([[[1.0, 1e-6, 1e-6]], [[1.0, 1e-6, 1e-6]]])
    baseline = prototype_loss()(slots[:, :, :1], gates[:, :, :1])
    slots[:, :, 1:] = torch.tensor([[[[100.0, -80.0], [-0.01, 40.0]]]])
    slots.requires_grad_()
    loss = prototype_loss()(slots, gates)
    torch.testing.assert_close(loss, baseline, rtol=0, atol=0)
    loss.backward()
    assert torch.isfinite(slots.grad).all()
    assert torch.count_nonzero(slots.grad[:, :, 1:]) == 0


def test_coverage_changes_active_slot_count_and_respects_minimum():
    attention = torch.tensor(
        [
            [[0.9, 0.05, 0.05]] * 4,
            [[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]],
        ]
    )
    gates = build_slot_gate(attention, rho=0.8, tau=0.7, k_min=2, eps=1e-6)
    torch.testing.assert_close((gates > 0.5).sum(dim=1), torch.tensor([2, 3]))
    assert torch.all((gates == 1.0) | (gates == 1e-6))
    assert not gates.requires_grad
