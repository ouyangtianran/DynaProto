from typing import Any, Dict, Optional, Tuple

import einops
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from dynaproto import modules, utils


@utils.make_build_fn(__name__, "loss")
def build(config, name: str):
    target_transform = None
    if config.get("target_transform"):
        target_transform = modules.build_module(config.get("target_transform"))
    cls = utils.get_class_by_name(__name__, name)
    if cls is not None:
        return cls(
            target_transform=target_transform,
            **utils.config_as_kwargs(config, ("target_transform",)),
        )
    return None


class Loss(nn.Module):
    """Base class for loss functions.

    Args:
        video_inputs: If true, assume inputs contain a time dimension.
        patch_inputs: If true, assume inputs have a one-dimensional patch dimension. If false,
            assume inputs have height, width dimensions.
        pred_dims: Dimensions [from, to) of prediction tensor to slice. Useful if only a
            subset of the predictions should be used in the loss, i.e. because the other dimensions
            are used in other losses.
        remove_last_n_frames: Number of frames to remove from the prediction before computing the
            loss. Only valid with video inputs. Useful if the last frame does not have a
            correspoding target.
        target_transform: Transform that can optionally be applied to the target.
    """

    def __init__(
        self,
        pred_key: str,
        target_key: str,
        video_inputs: bool = False,
        patch_inputs: bool = True,
        keep_input_dim: bool = False,
        pred_dims: Optional[Tuple[int, int]] = None,
        remove_last_n_frames: int = 0,
        target_transform: Optional[nn.Module] = None,
        input_key: Optional[str] = None,
        train_only: bool = False,
    ):
        super().__init__()
        self.pred_path = pred_key.split(".")
        self.target_path = target_key.split(".")
        self.video_inputs = video_inputs
        self.patch_inputs = patch_inputs
        self.keep_input_dim = keep_input_dim
        self.input_key = input_key
        self.n_expected_dims = (
            2 + (1 if patch_inputs or keep_input_dim else 2) + (1 if video_inputs else 0)
        )
        if pred_dims is not None:
            assert len(pred_dims) == 2
            self.pred_dims = slice(pred_dims[0], pred_dims[1])
        else:
            self.pred_dims = None
        self.remove_last_n_frames = remove_last_n_frames
        self.train_only = bool(train_only)
        if remove_last_n_frames > 0 and (not video_inputs):
            raise ValueError("`remove_last_n_frames > 0` only valid with `video_inputs==True`")
        self.target_transform = target_transform
        self.to_canonical_dims = self.get_dimension_canonicalizer()

    def get_dimension_canonicalizer(self) -> torch.nn.Module:
        """Return a module which reshapes tensor dimensions to (batch, n_positions, n_dims)."""
        if self.video_inputs:
            if self.patch_inputs:
                pattern = "B F P D -> B (F P) D"
            elif self.keep_input_dim:
                return torch.nn.Identity()
            else:
                pattern = "B F D H W -> B (F H W) D"
        elif self.patch_inputs:
            return torch.nn.Identity()
        else:
            pattern = "B D H W -> B (H W) D"
        return einops.layers.torch.Rearrange(pattern)

    def get_target(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> torch.Tensor:
        target = utils.read_path(outputs, elements=self.target_path, error=False)
        if target is None:
            target = utils.read_path(inputs, elements=self.target_path)
        target = target.detach()
        if self.target_transform:
            with torch.no_grad():
                if self.input_key is not None:
                    target = self.target_transform(target, inputs[self.input_key])
                else:
                    target = self.target_transform(target)
        target = self.to_canonical_dims(target)
        return target

    def get_prediction(self, outputs: Dict[str, Any]) -> torch.Tensor:
        prediction = utils.read_path(outputs, elements=self.pred_path)
        if prediction.ndim != self.n_expected_dims:
            raise ValueError(
                f"Prediction has {prediction.ndim} dimensions (and shape {prediction.shape}), "
                f"but expected it to have {self.n_expected_dims} dimensions."
            )
        if self.video_inputs and self.remove_last_n_frames > 0:
            prediction = prediction[:, : -self.remove_last_n_frames]
        prediction = self.to_canonical_dims(prediction)
        if self.pred_dims:
            prediction = prediction[..., self.pred_dims]
        return prediction

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement in subclasses")


class TorchLoss(Loss):
    """Wrapper around PyTorch loss functions."""

    def __init__(
        self,
        pred_key: str,
        target_key: str,
        loss: str,
        loss_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        loss_kwargs = loss_kwargs if loss_kwargs is not None else {}
        if hasattr(torch.nn, loss):
            self.loss_fn = getattr(torch.nn, loss)(reduction="mean", **loss_kwargs)
        else:
            raise ValueError(f"Loss function torch.nn.{loss} not found")
        self.positions_last = loss == "CrossEntropyLoss"

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.positions_last:
            prediction = prediction.transpose(-2, -1)
            target = target.transpose(-2, -1)
        return self.loss_fn(prediction, target)


class MSELoss(TorchLoss):
    def __init__(self, pred_key: str, target_key: str, **kwargs):
        super().__init__(pred_key, target_key, loss="MSELoss", **kwargs)


class Slot_Proto_Contrastive_Loss_Gate_1(Loss):
    """Clip prototype contrast with frame gates and prototypes gathered across GPUs."""

    def __init__(
        self,
        pred_key: str,
        target_key: str,
        temperature: float = 0.1,
        proto_temperature: Optional[float] = None,
        gate_threshold: float = 0.5,
        lambda_proto_proto: float = 1.0,
        term1_use_intra_video_neg: bool = True,
        term1_use_cross_video_neg: bool = False,
        term2_use_intra_video_neg: bool = True,
        term2_use_cross_video_neg: bool = True,
        cross_card: bool = True,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        self.temperature = temperature
        self.proto_temperature = proto_temperature if proto_temperature is not None else temperature
        self.gate_threshold = gate_threshold
        self.lambda_proto_proto = lambda_proto_proto
        self.term1_use_intra_video_neg = term1_use_intra_video_neg
        self.term1_use_cross_video_neg = term1_use_cross_video_neg
        self.term2_use_intra_video_neg = term2_use_intra_video_neg
        self.term2_use_cross_video_neg = term2_use_cross_video_neg
        self.cross_card = cross_card

    def get_prediction(self, outputs: Dict[str, Any]) -> torch.Tensor:
        slots = utils.read_path(outputs, elements=self.pred_path)
        if slots is None:
            raise ValueError(f"Prediction path `{'.'.join(self.pred_path)}` not found in outputs.")
        return slots

    def get_target(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> torch.Tensor:
        gates = utils.read_path(outputs, elements=self.target_path, error=False)
        if gates is None:
            gates = utils.read_path(inputs, elements=self.target_path)
        if gates is None:
            raise ValueError(
                f"Target path `{'.'.join(self.target_path)}` not found in outputs/inputs."
            )
        return gates.detach()

    def _dist_on(self) -> bool:
        return dist.is_available() and dist.is_initialized()

    @torch.no_grad()
    def _all_gather_varlen(self, x: torch.Tensor):
        """
        Gather variable-length tensors along dim0.
        Return: x_cat, sizes(list[int]), offset(int start index for this rank).
        Only dim0 can differ among ranks. x shape: [N, ...]
        """
        if not self._dist_on():
            return (x, [x.shape[0]], 0)
        rank = dist.get_rank()
        world = dist.get_world_size()
        device = x.device
        n_local = torch.tensor([x.shape[0]], device=device, dtype=torch.long)
        n_list = [torch.zeros_like(n_local) for _ in range(world)]
        dist.all_gather(n_list, n_local)
        sizes = [int(t.item()) for t in n_list]
        max_n = max(sizes) if len(sizes) > 0 else x.shape[0]
        offset = sum(sizes[:rank])
        if x.shape[0] < max_n:
            pad_shape = (max_n - x.shape[0],) + x.shape[1:]
            pad = torch.zeros(pad_shape, device=device, dtype=x.dtype)
            x_pad = torch.cat([x, pad], dim=0)
        else:
            x_pad = x
        out = [torch.empty_like(x_pad) for _ in range(world)]
        dist.all_gather(out, x_pad)
        out_trim = [out[r][: sizes[r]] for r in range(world)]
        x_cat = torch.cat(out_trim, dim=0)
        return (x_cat, sizes, offset)

    def _masked_infonce_from_logits(
        self, logits: torch.Tensor, pos_index: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """Single-positive masked InfoNCE: -log p(pos)."""
        very_neg = -10000.0
        logits_masked = logits.masked_fill(~valid_mask, very_neg)
        log_probs = F.log_softmax(logits_masked, dim=1)
        pos_lp = log_probs.gather(1, pos_index.view(-1, 1)).squeeze(1)
        return -pos_lp.mean()

    @torch.no_grad()
    def _global_video_base(self, B: int, device: torch.device) -> int:
        """
        prefix-sum base for global video id; only needed when cross_card is on.
        """
        if not (self.cross_card and self._dist_on()):
            return 0
        world = dist.get_world_size()
        rank = dist.get_rank()
        b_local = torch.tensor([B], device=device, dtype=torch.long)
        b_list = [torch.zeros_like(b_local) for _ in range(world)]
        dist.all_gather(b_list, b_local)
        b_sizes = [int(x.item()) for x in b_list]
        return sum(b_sizes[:rank])

    def forward(self, slots: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        if slots.ndim == 3:
            return slots.new_tensor(0.0)
        if slots.ndim != 4:
            raise ValueError(f"Expected slots [B, T, K, D], got {slots.shape}")
        B, T, K, D = slots.shape
        if gates is None:
            gates = slots.new_ones(B, T, K)
        else:
            if gates.ndim == 4 and gates.shape[-1] == 1:
                gates = gates.squeeze(-1)
            if gates.shape != (B, T, K):
                raise ValueError(
                    f"Expected gates [B, T, K], got {gates.shape} for slots {slots.shape}"
                )
        device = slots.device
        rank = dist.get_rank() if self._dist_on() else 0
        slots = F.normalize(slots, p=2.0, dim=-1)
        N = B * T * K
        z_flat = slots.reshape(N, D)
        g_flat = gates.reshape(N)
        b_ids = torch.arange(B, device=device).view(B, 1, 1).expand(B, T, K)
        k_ids = torch.arange(K, device=device).view(1, 1, K).expand(B, T, K)
        video_flat = b_ids.reshape(N)
        track_flat = (b_ids * K + k_ids).reshape(N)
        valid_slot_mask = g_flat > self.gate_threshold
        if not valid_slot_mask.any():
            return slots.new_tensor(0.0)
        num_tracks = B * K
        track_valid_mask = torch.zeros(num_tracks, dtype=torch.bool, device=device)
        track_valid_mask[track_flat[valid_slot_mask]] = True
        valid_track_indices = torch.nonzero(track_valid_mask, as_tuple=False).squeeze(1)
        M = valid_track_indices.numel()
        if M == 0:
            return slots.new_tensor(0.0)
        orig2comp = torch.full((num_tracks,), -1, dtype=torch.long, device=device)
        orig2comp[valid_track_indices] = torch.arange(M, device=device)
        slot_comp_idx = orig2comp[track_flat]
        valid_flat = valid_slot_mask & (slot_comp_idx >= 0)
        if not valid_flat.any():
            return slots.new_tensor(0.0)
        z_valid = z_flat[valid_flat]
        slot_comp_idx_valid = slot_comp_idx[valid_flat]
        video_valid = video_flat[valid_flat]
        proto_sum = torch.zeros(M, D, device=device)
        proto_sum.index_add_(0, slot_comp_idx_valid, z_valid)
        counts = torch.zeros(M, device=device)
        ones = torch.ones_like(slot_comp_idx_valid, dtype=counts.dtype)
        counts.index_add_(0, slot_comp_idx_valid, ones)
        prototypes = proto_sum / (counts.unsqueeze(1) + 1e-06)
        prototypes = F.normalize(prototypes, p=2.0, dim=-1)
        proto_track_idx = valid_track_indices
        proto_video_idx = proto_track_idx // K
        base = self._global_video_base(B, device)
        video_valid_global = video_valid + base
        proto_video_global = proto_video_idx + base
        use_term1_cross_pool = self.term1_use_cross_video_neg and self.cross_card and self._dist_on()
        if use_term1_cross_pool:
            z_g, z_sizes, z_off = self._all_gather_varlen(z_valid.detach())
            v_g, _, _ = self._all_gather_varlen(video_valid_global.detach())
            n_local = z_sizes[rank]
            z_all = torch.cat([z_g[:z_off], z_valid, z_g[z_off + n_local :]], dim=0)
            v_all = v_g
            local_start = z_off
            local_end = z_off + z_valid.shape[0]
        else:
            z_all = z_valid
            v_all = video_valid_global
            local_start = 0
            local_end = z_valid.shape[0]
        logits_ps = torch.matmul(prototypes, z_all.t()) / self.temperature
        Nall = logits_ps.shape[1]
        proto_ids = torch.arange(M, device=device).unsqueeze(1)
        pos_mask_local = slot_comp_idx_valid.unsqueeze(0) == proto_ids
        pos_mask_all = torch.zeros((M, Nall), dtype=torch.bool, device=device)
        pos_mask_all[:, local_start:local_end] = pos_mask_local
        valid_mask_term1 = torch.zeros((M, Nall), dtype=torch.bool, device=device)
        valid_mask_term1 |= pos_mask_all
        if self.term1_use_intra_video_neg:
            same_video_local = video_valid_global.unsqueeze(0) == proto_video_global.unsqueeze(1)
            diff_proto_local = slot_comp_idx_valid.unsqueeze(0) != proto_ids
            valid_mask_term1[:, local_start:local_end] |= same_video_local & diff_proto_local
        if self.term1_use_cross_video_neg:
            valid_mask_term1 |= v_all.unsqueeze(0) != proto_video_global.unsqueeze(1)
        very_neg = -10000.0
        valid_mask_term1 = valid_mask_term1 | pos_mask_all
        logits_masked = logits_ps.masked_fill(~valid_mask_term1, very_neg)
        log_probs = F.log_softmax(logits_masked, dim=1)
        pos_log_probs = log_probs[pos_mask_all]
        loss_proto_slot = -pos_log_probs.mean()
        loss_proto_proto = slots.new_tensor(0.0)
        if M > 1 and self.lambda_proto_proto > 0.0:
            use_term2_cross_pool = (
                self.term2_use_cross_video_neg and self.cross_card and self._dist_on()
            )
            if use_term2_cross_pool:
                prot_g, prot_sizes, prot_off = self._all_gather_varlen(prototypes.detach())
                pv_g, _, _ = self._all_gather_varlen(proto_video_global.detach())
                n_local_p = prot_sizes[rank]
                prot_all = torch.cat(
                    [prot_g[:prot_off], prototypes, prot_g[prot_off + n_local_p :]], dim=0
                )
                pv_all = pv_g
                pos_index_term2 = torch.arange(M, device=device) + prot_off
            else:
                prot_all = prototypes
                pv_all = proto_video_global
                pos_index_term2 = torch.arange(M, device=device)
            logits_pp = torch.matmul(prototypes, prot_all.t()) / self.proto_temperature
            Mall = logits_pp.shape[1]
            valid_mask_term2 = torch.zeros((M, Mall), dtype=torch.bool, device=device)
            valid_mask_term2.scatter_(1, pos_index_term2.view(-1, 1), True)
            if self.term2_use_intra_video_neg:
                same_video = pv_all.unsqueeze(0) == proto_video_global.unsqueeze(1)
                not_self = torch.ones((M, Mall), dtype=torch.bool, device=device)
                not_self.scatter_(1, pos_index_term2.view(-1, 1), False)
                valid_mask_term2 |= same_video & not_self
            if self.term2_use_cross_video_neg:
                valid_mask_term2 |= pv_all.unsqueeze(0) != proto_video_global.unsqueeze(1)
            loss_proto_proto = self._masked_infonce_from_logits(
                logits=logits_pp, pos_index=pos_index_term2, valid_mask=valid_mask_term2
            )
        return loss_proto_slot + self.lambda_proto_proto * loss_proto_proto
