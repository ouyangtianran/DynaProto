from typing import Dict, List, Optional, Tuple

import timm.layers.pos_embed
import torch
from torch import nn

from dynaproto.modules import networks
from dynaproto.utils import make_build_fn


@make_build_fn(__name__, "decoder")
def build(config, name: str):
    return None


class MLPDecoder(nn.Module):
    """Decode active slots and combine their patch reconstructions with soft masks."""

    def __init__(
        self,
        inp_dim: int,
        outp_dim: int,
        hidden_dims: List[int],
        n_patches: int,
        activation: str = "relu",
        eval_output_size: Optional[Tuple[int]] = None,
        frozen: bool = False,
        gate_eps: float = 0.001,
    ):
        super().__init__()
        self.outp_dim = outp_dim
        self.n_patches = n_patches
        self.eval_output_size = list(eval_output_size) if eval_output_size else None
        self.gate_eps = gate_eps
        self.mlp = networks.MLP(
            inp_dim, outp_dim + 1, hidden_dims, activation=activation, frozen=frozen
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 1, n_patches, inp_dim) * inp_dim ** (-0.5))
        if frozen:
            self.pos_emb.requires_grad = False

    def forward(
        self, slots: torch.Tensor, gate: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        bs, n_slots, dims = slots.shape
        if not self.training and self.eval_output_size is not None:
            pos_emb = timm.layers.pos_embed.resample_abs_pos_embed(
                self.pos_emb.squeeze(1), new_size=self.eval_output_size, num_prefix_tokens=0
            ).unsqueeze(1)
        else:
            pos_emb = self.pos_emb
        P = pos_emb.shape[2]
        slots_with_pos = slots.view(bs, n_slots, 1, dims).expand(bs, n_slots, P, dims)
        slots_with_pos = slots_with_pos + pos_emb
        use_dynamic = gate is not None and torch.any(gate < 1.0 - 1e-06)
        if not use_dynamic:
            recons, alpha_logits = self.mlp(slots_with_pos).split((self.outp_dim, 1), dim=-1)
            alpha_logits = alpha_logits.squeeze(-1)
            if gate is not None:
                gate = gate.to(alpha_logits.dtype)
                gate_log = torch.log(gate.clamp_min(self.gate_eps))
                alpha_logits = alpha_logits + gate_log.unsqueeze(-1)
            alpha = torch.softmax(alpha_logits, dim=1)
            masks = alpha.unsqueeze(-1)
            recon = torch.sum(recons * masks, dim=1)
            return {"reconstruction": recon, "masks": alpha}
        gate = gate.view(bs, n_slots)
        N = bs * n_slots
        slots_flat = slots_with_pos.reshape(N, P, dims)
        gate_flat = gate.reshape(N)
        active = gate_flat > self.gate_eps
        if not torch.any(active):
            active = torch.ones_like(gate_flat, dtype=torch.bool)
        slots_active = slots_flat[active]
        recons_active, alpha_logits_active = self.mlp(slots_active).split((self.outp_dim, 1), dim=-1)
        dtype = slots_with_pos.dtype
        device = slots_with_pos.device
        recons_flat = torch.zeros((N, P, self.outp_dim), dtype=dtype, device=device)
        alpha_logits_flat = torch.full((N, P, 1), -10000.0, dtype=dtype, device=device)
        recons_active = recons_active.to(dtype)
        alpha_logits_active = alpha_logits_active.to(dtype)
        recons_flat[active] = recons_active
        alpha_logits_flat[active] = alpha_logits_active
        recons = recons_flat.view(bs, n_slots, P, self.outp_dim)
        alpha_logits = alpha_logits_flat.view(bs, n_slots, P)
        gate = gate.to(alpha_logits.dtype)
        gate_log = torch.log(gate.clamp_min(self.gate_eps))
        alpha_logits = alpha_logits + gate_log.unsqueeze(-1)
        alpha = torch.softmax(alpha_logits, dim=1)
        masks = alpha.unsqueeze(-1)
        recon = torch.sum(recons * masks, dim=1)
        return {"reconstruction": recon, "masks": alpha}
