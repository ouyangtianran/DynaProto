from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torchmetrics
from torch import nn
from torch.nn import functional as F
from torchvision.utils import make_grid

from dynaproto import configuration, losses, modules, optimizers, utils, visualizations
from dynaproto.data.transforms import Denormalize
from dynaproto.gate_slot import build_slot_gate, compute_slot_quality


def build(
    model_config: configuration.ModelConfig,
    optimizer_config,
    train_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
    val_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
):
    optimizer_builder = optimizers.OptimizerBuilder(**optimizer_config)
    initializer = modules.build_initializer(model_config.initializer)
    encoder = modules.build_encoder(model_config.encoder, "FrameEncoder")
    grouper = modules.build_grouper(model_config.grouper)
    decoder = modules.build_decoder(model_config.decoder)
    target_encoder = None
    if model_config.target_encoder:
        target_encoder = modules.build_encoder(model_config.target_encoder, "FrameEncoder")
        assert (
            model_config.target_encoder_input is not None
        ), "Please specify `target_encoder_input`."
    slot_gating_cfg = getattr(model_config, "slot_gating", None)
    input_type = model_config.get("input_type", "image")
    if input_type == "image":
        processor = modules.LatentProcessor(grouper, predictor=None)
    elif input_type == "video":
        encoder = modules.MapOverTime(encoder)
        decoder = modules.MapOverTime(decoder)
        if target_encoder:
            target_encoder = modules.MapOverTime(target_encoder)
        if model_config.predictor is not None:
            predictor = modules.build_module(model_config.predictor)
        else:
            predictor = None
        if model_config.latent_processor:
            lp_cfg = dict(model_config.latent_processor)
            processor = modules.build_video(
                lp_cfg, default_name="LatentProcessor", corrector=grouper, predictor=predictor
            )
        else:
            processor = modules.LatentProcessor(grouper, predictor)
        processor = modules.ScanOverTime(processor)
    else:
        raise ValueError(f"Unknown input type {input_type}")
    target_type = model_config.get("target_type", "features")
    if target_type == "input":
        default_target_key = input_type
    elif target_type == "features":
        if model_config.target_encoder_input is not None:
            default_target_key = "target_encoder.backbone_features"
        else:
            default_target_key = "encoder.backbone_features"
    else:
        raise ValueError(f"Unknown target type {target_type}. Should be `input` or `features`.")
    loss_defaults = {
        "pred_key": "decoder.reconstruction",
        "target_key": default_target_key,
        "video_inputs": input_type == "video",
        "patch_inputs": target_type == "features",
    }
    if model_config.losses is None:
        loss_fns = {"mse": losses.build(dict(**loss_defaults, name="MSELoss"))}
    else:
        loss_fns = {
            name: losses.build({**loss_defaults, **loss_config})
            for name, loss_config in model_config.losses.items()
        }
    if model_config.mask_resizers:
        mask_resizers = {
            name: modules.build_utils(resizer_config, "Resizer")
            for name, resizer_config in model_config.mask_resizers.items()
        }
    else:
        mask_resizers = {
            "decoder": modules.build_utils(
                {
                    "name": "Resizer",
                    "patch_inputs": target_type == "features",
                    "video_inputs": input_type == "video",
                    "resize_mode": "bilinear",
                }
            ),
            "grouping": modules.build_utils(
                {
                    "name": "Resizer",
                    "patch_inputs": True,
                    "video_inputs": input_type == "video",
                    "resize_mode": "bilinear",
                }
            ),
        }
    if model_config.masks_to_visualize:
        masks_to_visualize = model_config.masks_to_visualize
    else:
        masks_to_visualize = "decoder"
    model = ObjectCentricModel(
        optimizer_builder,
        initializer,
        encoder,
        processor,
        decoder,
        loss_fns,
        loss_weights=model_config.get("loss_weights", None),
        target_encoder=target_encoder,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        mask_resizers=mask_resizers,
        input_type=input_type,
        target_encoder_input=model_config.get("target_encoder_input", None),
        visualize=model_config.get("visualize", False),
        visualize_every_n_steps=model_config.get("visualize_every_n_steps", 1000),
        masks_to_visualize=masks_to_visualize,
        train_visualization_downsample=model_config.get("train_visualization_downsample", 1.0),
        train_log_original_inputs=model_config.get("train_log_original_inputs", True),
        train_log_individual_masks=model_config.get("train_log_individual_masks", True),
        slot_gating_cfg=slot_gating_cfg,
    )
    if model_config.load_weights:
        model.load_weights_from_checkpoint(model_config.load_weights, model_config.modules_to_load)
    return model


class ObjectCentricModel(pl.LightningModule):
    def __init__(
        self,
        optimizer_builder: Callable,
        initializer: nn.Module,
        encoder: nn.Module,
        processor: nn.Module,
        decoder: nn.Module,
        loss_fns: Dict[str, losses.Loss],
        *,
        loss_weights: Optional[Dict[str, float]] = None,
        target_encoder: Optional[nn.Module] = None,
        train_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
        val_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
        mask_resizers: Optional[Dict[str, modules.Resizer]] = None,
        input_type: str = "image",
        target_encoder_input: Optional[str] = None,
        visualize: bool = False,
        visualize_every_n_steps: Optional[int] = None,
        masks_to_visualize: Union[str, List[str]] = "decoder",
        train_visualization_downsample: float = 1.0,
        train_log_original_inputs: bool = True,
        train_log_individual_masks: bool = True,
        slot_gating_cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.optimizer_builder = optimizer_builder
        self.initializer = initializer
        self.encoder = encoder
        self.processor = processor
        self.decoder = decoder
        self.target_encoder = target_encoder
        sp_cfg = slot_gating_cfg or {}
        self.use_slot_gating = bool(sp_cfg.get("enable", False))
        self.cov_rho = float(sp_cfg.get("cov_rho", 0.8)) if self.use_slot_gating else None
        self.cov_tau = float(sp_cfg.get("cov_tau", 0.5)) if self.use_slot_gating else None
        self.cov_kmin = int(sp_cfg.get("k_min", 2)) if self.use_slot_gating else None
        self.gate_eps = float(sp_cfg.get("gate_eps", 1e-06)) if self.use_slot_gating else None
        self.novelty_alpha = sp_cfg.get("novelty_alpha", None) if self.use_slot_gating else None
        if loss_weights is not None:
            assert (
                loss_weights.keys() == loss_fns.keys()
            ), f"Loss weight keys {loss_weights.keys()} != {loss_fns.keys()}"
            loss_fns_filtered = {k: loss for k, loss in loss_fns.items() if loss_weights[k] != 0.0}
            loss_weights_filtered = {
                k: loss for k, loss in loss_weights.items() if loss_weights[k] != 0.0
            }
            self.loss_fns = nn.ModuleDict(loss_fns_filtered)
            self.loss_weights = loss_weights_filtered
        else:
            self.loss_fns = nn.ModuleDict(loss_fns)
            self.loss_weights = {}
        self.mask_resizers = mask_resizers if mask_resizers else {}
        self.mask_resizers["segmentation"] = modules.Resizer(
            video_inputs=input_type == "video", resize_mode="nearest-exact"
        )
        self.mask_soft_to_hard = modules.SoftToHardMask()
        train_metrics = train_metrics or {}
        val_metrics = val_metrics or {}
        self.train_metrics = torch.nn.ModuleDict(train_metrics)
        self.val_metrics = torch.nn.ModuleDict(val_metrics)
        self.visualize = visualize
        if visualize:
            assert visualize_every_n_steps is not None
        self.visualize_every_n_steps = visualize_every_n_steps
        self.train_visualization_downsample = float(train_visualization_downsample)
        self.train_log_original_inputs = bool(train_log_original_inputs)
        self.train_log_individual_masks = bool(train_log_individual_masks)
        if isinstance(masks_to_visualize, str):
            masks_to_visualize = [masks_to_visualize]
        for key in masks_to_visualize:
            if key not in ("decoder", "grouping"):
                raise ValueError(f"Unknown mask type {key}. Should be `decoder` or `grouping`.")
        self.mask_keys_to_visualize = [f"{key}_masks" for key in masks_to_visualize]
        if input_type == "image":
            self.input_key = "image"
            self.expected_input_dims = 4
        elif input_type == "video":
            self.input_key = "video"
            self.expected_input_dims = 5
        else:
            raise ValueError(f"Unknown input type {input_type}. Should be `image` or `video`.")
        self.target_encoder_input_key = (
            target_encoder_input if target_encoder_input else self.input_key
        )

    def configure_optimizers(self):
        modules = {
            "initializer": self.initializer,
            "encoder": self.encoder,
            "processor": self.processor,
            "decoder": self.decoder,
        }
        if any((p.requires_grad for p in self.loss_fns.parameters())):
            modules["loss_fns"] = self.loss_fns
        return self.optimizer_builder(modules)

    def _compute_frame_slot_quality(self, grouping_masks: torch.Tensor) -> torch.Tensor:
        """Compute per-frame slot quality q for grouping masks [B, T, K, L]."""
        assert grouping_masks.ndim == 4, f"Expected [B, T, K, L], got {grouping_masks.shape}"
        _, t_steps, _, _ = grouping_masks.shape
        quality_list: List[torch.Tensor] = []
        for t in range(t_steps):
            attn_t = grouping_masks[:, t]
            attn_tokens = attn_t.transpose(-1, -2)
            quality_list.append(compute_slot_quality(attn_tokens))
        return torch.stack(quality_list, dim=1)

    def _build_frame_video_gates(self, grouping_masks: torch.Tensor) -> torch.Tensor:
        """Compute frame-level coverage gates for grouping masks shaped [B, T, K, L]."""
        assert grouping_masks.ndim == 4, f"Expected [B, T, K, L], got {grouping_masks.shape}"
        gate_list = []
        for t in range(grouping_masks.shape[1]):
            attn_tokens = grouping_masks[:, t].transpose(-1, -2)
            gate_list.append(
                build_slot_gate(
                    attn_tokens,
                    rho=self.cov_rho,
                    tau=self.cov_tau,
                    k_min=self.cov_kmin,
                    eps=self.gate_eps,
                    novelty_alpha=self.novelty_alpha,
                )
            )
        return torch.stack(gate_list, dim=1)

    def _build_video_gates(
        self, processor_output: Dict[str, Any]
    ) -> Optional[Dict[str, torch.Tensor]]:
        if not self.use_slot_gating or self.expected_input_dims != 5:
            return None
        corrector_out = processor_output.get("corrector", None)
        if not isinstance(corrector_out, Mapping):
            return None
        grouping_masks = corrector_out.get("masks", None)
        if grouping_masks is None:
            return None
        frame_quality = self._compute_frame_slot_quality(grouping_masks)
        frame_gates = self._build_frame_video_gates(grouping_masks)
        return {
            "frame_quality": frame_quality,
            "frame_scores": frame_quality,
            "frame_gates": frame_gates,
            "gates": frame_gates,
            "decoder_gates": frame_gates,
        }

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        encoder_input = inputs[self.input_key]
        assert encoder_input.ndim == self.expected_input_dims
        batch_size = len(encoder_input)
        encoder_output = self.encoder(encoder_input)
        slots_initial = self.initializer(batch_size=batch_size)
        processor_output = self.processor(slots_initial, encoder_output["features"])
        slots_raw = processor_output["state"]
        if self.expected_input_dims == 5:
            gate_outputs = self._build_video_gates(processor_output)
            if gate_outputs is None:
                B, T, K, _ = slots_raw.shape
                ones = slots_raw.new_ones(B, T, K)
                gate_outputs = {"frame_gates": ones, "gates": ones, "decoder_gates": ones}
            processor_output.update(gate_outputs)
        else:
            B, K, _ = slots_raw.shape
            processor_output["gates"] = slots_raw.new_ones(B, 1, K)
            processor_output["decoder_gates"] = slots_raw.new_ones(B, K)
        processor_output["state_raw"] = slots_raw
        if self.expected_input_dims == 5:
            decoder_gates = processor_output["decoder_gates"]
            slots_for_decoder = slots_raw * decoder_gates.unsqueeze(-1)
            decoder_output = self.decoder(slots_for_decoder, decoder_gates)
        else:
            decoder_output = self.decoder(slots_raw)
        outputs = {
            "batch_size": batch_size,
            "encoder": encoder_output,
            "processor": processor_output,
            "decoder": decoder_output,
        }
        outputs["targets"] = self.get_targets(inputs, outputs)
        return outputs

    def process_masks(
        self,
        masks: torch.Tensor,
        inputs: Dict[str, Any],
        resizer: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if masks is None:
            return (None, None, None)
        if resizer is None:
            masks_for_vis = masks
            masks_for_vis_hard = self.mask_soft_to_hard(masks)
            masks_for_metrics_hard = masks_for_vis_hard
        else:
            masks_for_vis = resizer(masks, inputs[self.input_key])
            masks_for_vis_hard = self.mask_soft_to_hard(masks_for_vis)
            target_masks = inputs.get("segmentations")
            if target_masks is not None and masks_for_vis.shape[-2:] != target_masks.shape[-2:]:
                masks_for_metrics = resizer(masks, target_masks)
                masks_for_metrics_hard = self.mask_soft_to_hard(masks_for_metrics)
            else:
                masks_for_metrics_hard = masks_for_vis_hard
        return (masks_for_vis, masks_for_vis_hard, masks_for_metrics_hard)

    @torch.no_grad()
    def aux_forward(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Compute auxilliary outputs only needed for metrics and visualisations."""
        decoder_masks = outputs["decoder"].get("masks")
        decoder_masks, decoder_masks_hard, decoder_masks_metrics_hard = self.process_masks(
            decoder_masks, inputs, self.mask_resizers.get("decoder")
        )
        grouping_masks = outputs["processor"]["corrector"].get("masks")
        grouping_masks, grouping_masks_hard, grouping_masks_metrics_hard = self.process_masks(
            grouping_masks, inputs, self.mask_resizers.get("grouping")
        )
        aux_outputs = {}
        if decoder_masks is not None:
            aux_outputs["decoder_masks"] = decoder_masks
        if decoder_masks_hard is not None:
            aux_outputs["decoder_masks_vis_hard"] = decoder_masks_hard
        if decoder_masks_metrics_hard is not None:
            aux_outputs["decoder_masks_hard"] = decoder_masks_metrics_hard
        if grouping_masks is not None:
            aux_outputs["grouping_masks"] = grouping_masks
        if grouping_masks_hard is not None:
            aux_outputs["grouping_masks_vis_hard"] = grouping_masks_hard
        if grouping_masks_metrics_hard is not None:
            aux_outputs["grouping_masks_hard"] = grouping_masks_metrics_hard
        return aux_outputs

    def get_targets(
        self, inputs: Dict[str, Any], outputs: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        if self.target_encoder:
            target_encoder_input = inputs[self.target_encoder_input_key]
            assert target_encoder_input.ndim == self.expected_input_dims
            with torch.no_grad():
                encoder_output = self.target_encoder(target_encoder_input)
            outputs["target_encoder"] = encoder_output
        targets = {}
        for name, loss_fn in self.loss_fns.items():
            if self._skip_loss_for_current_mode(loss_fn):
                continue
            targets[name] = loss_fn.get_target(inputs, outputs)
        return targets

    def _skip_loss_for_current_mode(self, loss_fn: losses.Loss) -> bool:
        return not self.training and bool(getattr(loss_fn, "train_only", False))

    def compute_loss(self, outputs: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        losses = {}
        for name, loss_fn in self.loss_fns.items():
            if self._skip_loss_for_current_mode(loss_fn):
                continue
            prediction = loss_fn.get_prediction(outputs)
            target = outputs["targets"][name]
            losses[name] = loss_fn(prediction, target)
        losses_weighted = []
        for name, loss in losses.items():
            weight = self.loss_weights.get(name, 1.0)
            losses_weighted.append(loss * weight)
        if not losses_weighted:
            raise ValueError("No active losses for current mode.")
        total_loss = torch.stack(losses_weighted).sum()
        return (total_loss, losses)

    @staticmethod
    def _maybe_add_processor_stats_to_log(
        log_dict: Dict[str, Any], outputs: Dict[str, Any], prefix: str
    ) -> None:
        processor_outputs = outputs.get("processor", {})
        if not isinstance(processor_outputs, Mapping):
            return
        slot_quality = processor_outputs.get("frame_quality")
        if isinstance(slot_quality, torch.Tensor):
            log_dict[f"{prefix}/slot_quality_mean"] = slot_quality.detach().mean()
        decoder_gates = processor_outputs.get("decoder_gates")
        if isinstance(decoder_gates, torch.Tensor):
            log_dict[f"{prefix}/gate_mean"] = (decoder_gates.detach() > 0.5).float().mean()

    def training_step(self, batch: Dict[str, Any], batch_idx: int):
        outputs = self.forward(batch)
        if self.train_metrics or (
            self.visualize and self.trainer.global_step % self.visualize_every_n_steps == 0
        ):
            aux_outputs = self.aux_forward(batch, outputs)
        total_loss, losses = self.compute_loss(outputs)
        if len(losses) == 1:
            loss_name, loss_value = next(iter(losses.items()))
            to_log = {"train/loss": total_loss, f"train/{loss_name}": loss_value}
        else:
            to_log = {f"train/{name}": loss for name, loss in losses.items()}
            to_log["train/loss"] = total_loss
        self._maybe_add_processor_stats_to_log(to_log, outputs, prefix="train")
        if self.train_metrics:
            for key, metric in self.train_metrics.items():
                values = metric(**batch, **outputs, **aux_outputs)
                self._add_metric_to_log(to_log, f"train/{key}", values)
                metric.reset()
        self.log_dict(to_log, on_step=True, on_epoch=False, batch_size=outputs["batch_size"])
        self.log("step", self.global_step, prog_bar=False, on_step=True, on_epoch=False)
        del outputs
        if (
            self.visualize
            and self.trainer.global_step % self.visualize_every_n_steps == 0
            and (self.global_rank == 0)
        ):
            self._log_inputs(
                batch[self.input_key],
                {key: aux_outputs[f"{key}_hard"] for key in self.mask_keys_to_visualize},
                mode="train",
                log_input=self.train_log_original_inputs,
                spatial_downsample_factor=self.train_visualization_downsample,
            )
            if self.train_log_individual_masks:
                self._log_masks(
                    aux_outputs,
                    self.mask_keys_to_visualize,
                    mode="train",
                    spatial_downsample_factor=self.train_visualization_downsample,
                )
        return total_loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int):
        orig_batch = batch
        skip_metrics = False
        sanity_checking = bool(getattr(self.trainer, "sanity_checking", False))
        if "batch_padding_mask" in batch:
            padding_mask = batch["batch_padding_mask"]
            trimmed = self._remove_padding(batch, padding_mask)
            if trimmed is None:
                skip_metrics = True
                batch = {}
                for k, v in orig_batch.items():
                    if k == "batch_padding_mask":
                        continue
                    if isinstance(v, torch.Tensor):
                        batch[k] = v[:1]
                    elif isinstance(v, list):
                        batch[k] = [v[0]]
                    else:
                        batch[k] = v
            else:
                batch = trimmed
        outputs = self.forward(batch)
        needs_aux_outputs = (
            not sanity_checking
            and (not skip_metrics)
            and (
                bool(self.val_metrics)
                or (self.visualize and batch_idx == 0 and (self.global_rank == 0))
            )
        )
        aux_outputs = self.aux_forward(batch, outputs) if needs_aux_outputs else {}
        total_loss, losses = self.compute_loss(outputs)
        if len(losses) == 1:
            loss_name, loss_value = next(iter(losses.items()))
            to_log = {"val/loss": total_loss, f"val/{loss_name}": loss_value}
        else:
            to_log = {f"val/{name}": loss for name, loss in losses.items()}
            to_log["val/loss"] = total_loss
        self._maybe_add_processor_stats_to_log(to_log, outputs, prefix="val")
        if not sanity_checking and (not skip_metrics) and self.val_metrics:
            for metric in self.val_metrics.values():
                metric.update(**batch, **outputs, **aux_outputs)
        self.log_dict(
            to_log, on_step=False, on_epoch=True, batch_size=outputs["batch_size"], prog_bar=True
        )
        if (
            not sanity_checking
            and (not skip_metrics)
            and self.visualize
            and (batch_idx == 0)
            and (self.global_rank == 0)
        ):
            masks_to_vis = {
                key: aux_outputs[f"{key}_vis_hard"] for key in self.mask_keys_to_visualize
            }
            if batch["segmentations"].shape[-2:] != batch[self.input_key].shape[-2:]:
                masks_to_vis["segmentations"] = self.mask_resizers["segmentation"](
                    batch["segmentations"], batch[self.input_key]
                )
            else:
                masks_to_vis["segmentations"] = batch["segmentations"]
            self._log_inputs(batch[self.input_key], masks_to_vis, mode="val")
            self._log_masks(aux_outputs, self.mask_keys_to_visualize, mode="val")

    def validation_epoch_end(self, outputs):
        if getattr(self.trainer, "sanity_checking", False):
            return
        if self.val_metrics:
            to_log = {}
            for key, metric in self.val_metrics.items():
                self._add_metric_to_log(to_log, f"val/{key}", metric.compute())
                metric.reset()
            self.log_dict(to_log, prog_bar=True)

    @staticmethod
    def _add_metric_to_log(
        log_dict: Dict[str, Any], name: str, values: Union[torch.Tensor, Dict[str, torch.Tensor]]
    ):
        if isinstance(values, dict):
            for k, v in values.items():
                log_dict[f"{name}/{k}"] = v
        else:
            log_dict[name] = values

    def _log_inputs(
        self,
        inputs: torch.Tensor,
        masks_by_name: Dict[str, torch.Tensor],
        mode: str,
        step: Optional[int] = None,
        log_input: bool = True,
        spatial_downsample_factor: float = 1.0,
    ):
        denorm = Denormalize(input_type=self.input_key)
        if step is None:
            step = self.trainer.global_step
        if self.input_key == "video":
            video = torch.stack([denorm(video) for video in inputs])
            if spatial_downsample_factor != 1.0:
                video = self._downsample_spatial_tensor(
                    video, spatial_downsample_factor, mode="bilinear"
                )
            if log_input:
                self._log_video(f"{mode}/{self.input_key}", video, global_step=step)
            for mask_name, masks in masks_by_name.items():
                if spatial_downsample_factor != 1.0:
                    masks = self._downsample_spatial_tensor(
                        masks, spatial_downsample_factor, mode="nearest-exact"
                    )
                video_with_masks = visualizations.mix_videos_with_masks(video, masks)
                self._log_video(f"{mode}/video_with_{mask_name}", video_with_masks, global_step=step)
        elif self.input_key == "image":
            image = denorm(inputs)
            if spatial_downsample_factor != 1.0:
                image = self._downsample_spatial_tensor(
                    image, spatial_downsample_factor, mode="bilinear"
                )
            if log_input:
                self._log_images(f"{mode}/{self.input_key}", image, global_step=step)
            for mask_name, masks in masks_by_name.items():
                if spatial_downsample_factor != 1.0:
                    masks = self._downsample_spatial_tensor(
                        masks, spatial_downsample_factor, mode="nearest-exact"
                    )
                image_with_masks = visualizations.mix_images_with_masks(image, masks)
                self._log_images(
                    f"{mode}/image_with_{mask_name}", image_with_masks, global_step=step
                )
        else:
            raise ValueError(f"input_type should be 'image' or 'video', but got '{self.input_key}'")

    def _log_masks(
        self,
        aux_outputs,
        mask_keys=("decoder_masks",),
        mode="val",
        types: tuple = ("frames",),
        step: Optional[int] = None,
        spatial_downsample_factor: float = 1.0,
    ):
        if step is None:
            step = self.trainer.global_step
        for mask_key in mask_keys:
            if mask_key in aux_outputs:
                masks = aux_outputs[mask_key]
                if spatial_downsample_factor != 1.0:
                    masks = self._downsample_spatial_tensor(
                        masks, spatial_downsample_factor, mode="nearest-exact"
                    )
                if self.input_key == "video":
                    _, f, n_obj, H, W = masks.shape
                    first_masks = masks[0].permute(1, 0, 2, 3)
                    first_masks_inverted = 1 - first_masks.reshape(n_obj, f, 1, H, W)
                    self._log_video(
                        f"{mode}/{mask_key}",
                        first_masks_inverted,
                        global_step=step,
                        n_examples=n_obj,
                        types=types,
                    )
                elif self.input_key == "image":
                    _, n_obj, H, W = masks.shape
                    first_masks_inverted = 1 - masks[0].reshape(n_obj, 1, H, W)
                    self._log_images(
                        f"{mode}/{mask_key}",
                        first_masks_inverted,
                        global_step=step,
                        n_examples=n_obj,
                    )
                else:
                    raise ValueError(
                        f"input_type should be 'image' or 'video', but got '{self.input_key}'"
                    )

    def _log_video(
        self,
        name: str,
        data: torch.Tensor,
        global_step: int,
        n_examples: int = 8,
        max_frames: int = 8,
        types: tuple = ("frames",),
    ):
        data = data[:n_examples]
        logger = self._get_tensorboard_logger()
        if logger is not None:
            if "video" in types:
                logger.experiment.add_video(f"{name}/video", data, global_step=global_step)
            if "frames" in types:
                _, num_frames, _, _, _ = data.shape
                num_frames = min(max_frames, num_frames)
                data = data[:, :num_frames]
                data = data.flatten(0, 1)
                logger.experiment.add_image(
                    f"{name}/frames", make_grid(data, nrow=num_frames), global_step=global_step
                )

    def _save_video(self, name: str, data: torch.Tensor, global_step: int):
        assert (
            data.shape[0] == 1
        ), f"Only single videos saving are supported, but shape is: {data.shape}"
        data = data.cpu().numpy()[0].transpose(0, 2, 3, 1)
        data_dir = self.save_data_dir / name
        data_dir.mkdir(parents=True, exist_ok=True)
        np.save(data_dir / f"{global_step}.npy", data)

    def _log_images(self, name: str, data: torch.Tensor, global_step: int, n_examples: int = 8):
        n_examples = min(n_examples, data.shape[0])
        data = data[:n_examples]
        logger = self._get_tensorboard_logger()
        if logger is not None:
            logger.experiment.add_image(
                f"{name}/images", make_grid(data, nrow=n_examples), global_step=global_step
            )

    @staticmethod
    def _downsample_spatial_tensor(
        data: torch.Tensor, scale_factor: float, mode: str = "bilinear"
    ) -> torch.Tensor:
        if scale_factor <= 0:
            raise ValueError(f"scale_factor should be > 0, but got {scale_factor}")
        if scale_factor == 1.0:
            return data
        if data.ndim not in (4, 5):
            raise ValueError(f"Expected 4D/5D tensor for visualization downsample, got {data.shape}")
        spatial_size = data.shape[-2:]
        new_size = (
            max(1, int(round(spatial_size[0] * scale_factor))),
            max(1, int(round(spatial_size[1] * scale_factor))),
        )
        if new_size == spatial_size:
            return data
        if data.ndim == 5:
            prefix = data.shape[:2]
            channels = data.shape[2]
            flat = data.reshape(-1, channels, *spatial_size)
        else:
            prefix = data.shape[:1]
            channels = data.shape[1]
            flat = data
        if mode in ("linear", "bilinear", "bicubic", "trilinear"):
            resized = F.interpolate(flat, size=new_size, mode=mode, align_corners=False)
        else:
            resized = F.interpolate(flat, size=new_size, mode=mode)
        if data.ndim == 5:
            return resized.reshape(*prefix, channels, *new_size)
        return resized

    @staticmethod
    def _remove_padding(
        batch: Dict[str, Any], padding_mask: torch.Tensor
    ) -> Optional[Dict[str, Any]]:
        if torch.all(padding_mask):
            return None
        mask = ~padding_mask
        mask_as_idxs = torch.arange(len(mask))[mask.cpu()]
        output = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                output[key] = value[mask]
            elif isinstance(value, list):
                output[key] = [value[idx] for idx in mask_as_idxs]
        return output

    def _get_tensorboard_logger(self):
        if self.loggers is not None:
            for logger in self.loggers:
                if isinstance(logger, pl.loggers.tensorboard.TensorBoardLogger):
                    return logger
        elif isinstance(self.logger, pl.loggers.tensorboard.TensorBoardLogger):
            return self.logger

    def on_load_checkpoint(self, checkpoint):
        """Reset elapsed time while preserving optimizer and scheduler states for resume."""
        if "callbacks" in checkpoint and "Timer" in checkpoint["callbacks"]:
            checkpoint["callbacks"]["Timer"]["time_elapsed"] = {
                "train": 0.0,
                "sanity_check": 0.0,
                "validate": 0.0,
                "test": 0.0,
                "predict": 0.0,
            }

    def load_weights_from_checkpoint(
        self, checkpoint_path: str, module_mapping: Optional[Dict[str, str]] = None
    ):
        """Load weights from a checkpoint into the specified modules."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if module_mapping is None:
            module_mapping = {
                key.split(".")[0]: key.split(".")[0]
                for key in checkpoint
                if hasattr(self, key.split(".")[0])
            }
        for dest_module, source_module in module_mapping.items():
            try:
                module = utils.read_path(self, dest_module)
            except ValueError:
                raise ValueError(f"Module {dest_module} could not be retrieved from model") from None
            state_dict = {}
            for key, weights in checkpoint.items():
                if key.startswith(source_module):
                    if key != source_module:
                        key = key[len(source_module + ".") :]
                    state_dict[key] = weights
            if len(state_dict) == 0:
                raise ValueError(
                    f"No weights for module {source_module} found in checkpoint {checkpoint_path}."
                )
            module.load_state_dict(state_dict)
