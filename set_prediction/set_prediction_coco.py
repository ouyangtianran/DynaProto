#!/usr/bin/env python3
"""Set prediction probing on COCO using DynaProto slots.

This script:
- Builds per-image object sets from COCO instance annotations.
- Extracts DynaProto slots (no decoder) for each image.
- Trains a probe to predict a *set* of (category, x, y) using Hungarian matching.

Supports single-GPU and torchrun/DDP.
Defaults match the August rerun: 15,000 steps, global batch 64, all objects,
and FP32 slot extraction on 10k train / 1k held-out / full COCO validation.
"""

from __future__ import annotations

import argparse
import math
import os
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from pycocotools.coco import COCO
from scipy.optimize import linear_sum_assignment
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from dynaproto import models

# COCO mapping used in many probing scripts:
# CAT_LIST.index(category_id) gives 0..80, where 0 is reserved for background.
CAT_LIST = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
]
NUM_CLASSES = 80

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _dist_info() -> Tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size, rank, local_rank


def _is_dist() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _setup_distributed(device: torch.device) -> torch.device:
    if not _is_dist():
        return device

    world_size, _, local_rank = _dist_info()
    backend = "nccl" if torch.cuda.is_available() and device.type == "cuda" else "gloo"
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")

    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    if _is_main():
        print(f"[ddp] world_size={world_size} backend={backend}")
    return device


def _per_rank_batch_size(global_batch_size: int, world_size: int) -> int:
    global_batch_size = int(global_batch_size)
    world_size = int(world_size)
    if global_batch_size <= 0:
        raise ValueError(f"Global batch size must be positive, got {global_batch_size}")
    if world_size <= 0:
        raise ValueError(f"World size must be positive, got {world_size}")
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"Global batch size {global_batch_size} must be divisible by world size {world_size}"
        )
    return global_batch_size // world_size


@dataclass(frozen=True)
class ObjectTarget:
    classes: torch.Tensor  # [N] long in [0..79]
    coords: torch.Tensor  # [N,2] float in [0,1]
    areas: torch.Tensor  # [N] long

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {"classes": self.classes, "coords": self.coords, "areas": self.areas}


def deterministic_transform(
    img: Image.Image,
    mask_instance: Image.Image,
    mask_class: Image.Image,
    mask_ignore: Image.Image,
    *,
    image_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Keep the original probing transform: short-side 224, short-side image_size, center crop.
    img = TF.resize(img, size=224, interpolation=InterpolationMode.BILINEAR)
    img = TF.resize(img, size=image_size, interpolation=InterpolationMode.BILINEAR)
    img = TF.center_crop(img, output_size=[image_size, image_size])
    img_t = TF.to_tensor(img)
    img_t = TF.normalize(img_t, IMAGENET_MEAN, IMAGENET_STD)

    def _t_mask(m: Image.Image) -> torch.Tensor:
        m = TF.resize(m, size=224, interpolation=InterpolationMode.NEAREST)
        m = TF.resize(m, size=image_size, interpolation=InterpolationMode.NEAREST)
        m = TF.center_crop(m, output_size=[image_size, image_size])
        t = TF.pil_to_tensor(m).squeeze(0).long()
        return t

    mi = _t_mask(mask_instance)
    mc = _t_mask(mask_class)
    mg = _t_mask(mask_ignore)
    return img_t, mi, mc, mg


def _resolve_coco_img_dir(root: str, split: str, year: str) -> str:
    d1 = os.path.join(root, f"{split}{year}")
    if os.path.isdir(d1):
        return d1
    d2 = os.path.join(root, "images", f"{split}{year}")
    if os.path.isdir(d2):
        return d2
    raise FileNotFoundError(f"Cannot find image dir: {d1} or {d2}")


def masks_to_properties(
    mask_instance: torch.Tensor,  # [H,W] long, 0=bg
    mask_class: torch.Tensor,  # [H,W] long, 0=bg, 1..80 (CAT_LIST index)
    mask_ignore: Optional[torch.Tensor],  # [H,W] 1=overlap
    *,
    take_topk: int,
    cap_to_K: int,
    ignore_overlaps: bool,
    min_area: int,
) -> Optional[ObjectTarget]:
    H, W = mask_instance.shape
    if mask_ignore is not None:
        if mask_ignore.ndim == 3:
            mask_ignore = mask_ignore.squeeze(0)
        mask_ignore = mask_ignore != 0

    if ignore_overlaps and (mask_ignore is not None):
        valid = ~mask_ignore
        mask_instance = mask_instance * valid
        mask_class = mask_class * valid

    inst_ids = torch.unique(mask_instance)
    inst_ids = inst_ids[inst_ids != 0]

    objs: List[Tuple[int, int, float, float]] = []  # (area, cls80, x, y)
    for iid in inst_ids.tolist():
        m = mask_instance == int(iid)
        area = int(m.sum().item())
        if area < int(min_area):
            continue
        cls_vals = mask_class[m]
        if cls_vals.numel() == 0:
            continue
        cls = int(torch.mode(cls_vals).values.item())
        if cls <= 0:
            continue
        cls80 = cls - 1
        if cls80 < 0 or cls80 >= NUM_CLASSES:
            continue

        ys, xs = torch.nonzero(m, as_tuple=True)
        if xs.numel() == 0:
            continue
        x = float(xs.float().mean().item() / max(1, (W - 1)))
        y = float(ys.float().mean().item() / max(1, (H - 1)))
        objs.append((area, cls80, x, y))

    if not objs:
        return None

    objs.sort(key=lambda t: t[0], reverse=True)
    if int(take_topk) > 0:
        objs = objs[: int(take_topk)]
    if int(cap_to_K) > 0 and len(objs) > int(cap_to_K):
        objs = objs[: int(cap_to_K)]

    classes = torch.tensor([o[1] for o in objs], dtype=torch.long)
    coords = torch.tensor([[o[2], o[3]] for o in objs], dtype=torch.float32)
    areas = torch.tensor([o[0] for o in objs], dtype=torch.long)
    return ObjectTarget(classes=classes, coords=coords, areas=areas)


class COCOPropertyDataset(Dataset):
    def __init__(
        self,
        *,
        coco_root: str,
        split: str,
        year: str,
        image_size: int,
        img_ids: Optional[List[int]],
        take_topk: int,
        cap_to_K: int,
        ignore_overlaps: bool,
        min_area: int,
        retry: int = 1,
        coco: Optional[COCO] = None,
    ):
        super().__init__()
        assert split in ["train", "val"], f"Unexpected split={split}"
        self.split = split
        self.year = str(year)
        self.image_size = int(image_size)
        self.take_topk = int(take_topk)
        self.cap_to_K = int(cap_to_K)
        self.ignore_overlaps = bool(ignore_overlaps)
        self.min_area = int(min_area)
        self.retry = int(retry)

        ann_file = os.path.join(coco_root, "annotations", f"instances_{split}{self.year}.json")
        if not os.path.isfile(ann_file):
            raise FileNotFoundError(f"Annotation file not found: {ann_file}")
        self.coco = coco if coco is not None else COCO(ann_file)
        self.img_dir = _resolve_coco_img_dir(coco_root, split, self.year)

        all_ids = list(self.coco.imgs.keys())
        self.ids = all_ids if img_ids is None else list(img_ids)

    def __len__(self) -> int:
        return len(self.ids)

    def _build_masks(self, img_id: int) -> Tuple[Image.Image, Image.Image, Image.Image]:
        meta = self.coco.loadImgs(img_id)[0]
        h, w = int(meta["height"]), int(meta["width"])

        seg_mask = np.zeros((h, w), dtype=np.uint8)  # class index in CAT_LIST (1..80)
        inst_mask = np.zeros((h, w), dtype=np.uint8)  # instance id (1..n)
        overlap = np.zeros((h, w), dtype=np.uint8)

        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        inst_i = 0
        for ann in anns:
            cat_id = int(ann.get("category_id", 0))
            if cat_id not in CAT_LIST:
                continue
            c = int(CAT_LIST.index(cat_id))  # 0..80
            if c == 0:
                continue
            m = self.coco.annToMask(ann).astype(np.uint8)
            if m.sum() == 0:
                continue

            overlap += m
            inst_i += 1
            empty = inst_mask == 0
            inst_mask[empty] = inst_mask[empty] + (m[empty] * inst_i).astype(np.uint8)
            seg_mask[empty] = seg_mask[empty] + (m[empty] * c).astype(np.uint8)

        ignore_mask = (overlap > 1).astype(np.uint8)
        return Image.fromarray(inst_mask), Image.fromarray(seg_mask), Image.fromarray(ignore_mask)

    def __getitem__(self, index: int):
        last_img_t: Optional[torch.Tensor] = None
        for _ in range(max(1, self.retry)):
            img_id = int(self.ids[index])
            meta = self.coco.loadImgs(img_id)[0]
            img = Image.open(os.path.join(self.img_dir, meta["file_name"])).convert("RGB")
            mi_pil, mc_pil, mg_pil = self._build_masks(img_id)
            img_t, mi, mc, mg = deterministic_transform(
                img,
                mi_pil,
                mc_pil,
                mg_pil,
                image_size=self.image_size,
            )
            last_img_t = img_t

            tgt = masks_to_properties(
                mi,
                mc,
                mg,
                take_topk=self.take_topk,
                cap_to_K=self.cap_to_K,
                ignore_overlaps=self.ignore_overlaps,
                min_area=self.min_area,
            )
            if tgt is not None:
                return img_t, tgt.as_dict()
            index = (index + 1) % len(self.ids)

        if last_img_t is None:
            raise RuntimeError("COCOPropertyDataset has no image to return")
        target = {
            "classes": torch.zeros(0, dtype=torch.long),
            "coords": torch.zeros(0, 2, dtype=torch.float32),
            "areas": torch.zeros(0, dtype=torch.long),
        }
        return last_img_t, target


def collate_varlen(batch):
    imgs, tgts = zip(*batch)
    return torch.stack(imgs, 0), list(tgts)


class DistributedEvalSampler(Sampler):
    """Partition evaluation indices without adding repeated samples."""

    def __init__(self, dataset, num_replicas=None, rank=None):
        world_size, process_rank, _ = _dist_info()
        self.num_replicas = world_size if num_replicas is None else int(num_replicas)
        self.rank = process_rank if rank is None else int(rank)
        if self.num_replicas < 1 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("Invalid distributed sampler rank or world size.")
        self.size = len(dataset)

    def __iter__(self):
        return iter(range(self.rank, self.size, self.num_replicas))

    def __len__(self):
        return len(range(self.rank, self.size, self.num_replicas))


class LinearProbe(nn.Module):
    def __init__(self, d: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.cls = nn.Linear(d, num_classes)
        self.xy = nn.Linear(d, 2)

    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cls(slots), self.xy(slots)


class MLPProbe(nn.Module):
    def __init__(
        self, d: int, num_classes: int = NUM_CLASSES, hidden: int = 256, slope: float = 0.01
    ):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.act = nn.LeakyReLU(negative_slope=slope, inplace=True)
        self.cls = nn.Linear(hidden, num_classes)
        self.xy = nn.Linear(hidden, 2)

    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.act(self.fc1(slots))
        return self.cls(h), self.xy(h)


def hungarian_match_and_loss(
    cls_logits: torch.Tensor,  # [K,C]
    xy_pred: torch.Tensor,  # [K,2]
    tgt_cls: torch.Tensor,  # [N]
    tgt_xy_std: torch.Tensor,  # [N,2]
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    with torch.no_grad():
        logp = F.log_softmax(cls_logits, dim=-1)
        ce = -logp[:, tgt_cls]  # [K,N]
        mse = ((xy_pred[:, None, :] - tgt_xy_std[None, :, :]) ** 2).sum(-1)
        cost = (ce + mse).detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost)

    row = torch.as_tensor(row_ind, device=cls_logits.device, dtype=torch.long)
    col = torch.as_tensor(col_ind, device=cls_logits.device, dtype=torch.long)

    loss_cls = F.cross_entropy(cls_logits[row], tgt_cls[col])
    loss_xy = F.mse_loss(xy_pred[row], tgt_xy_std[col])
    return loss_cls + loss_xy, (row, col)


class FrozenSlotExtractor(nn.Module):
    """The frozen DynaProto path needed to obtain corrected slots."""

    def __init__(self, model: nn.Module, microbatch_size: int = 0):
        super().__init__()
        self.encoder = model.encoder
        self.initializer = model.initializer
        self.processor = model.processor
        self.input_key = model.input_key
        self.expected_input_dims = model.expected_input_dims
        self.microbatch_size = int(microbatch_size)

    def _forward_chunk(self, images: torch.Tensor) -> torch.Tensor:
        encoder_in = images
        if self.expected_input_dims == 5 and encoder_in.ndim == 4:
            encoder_in = encoder_in.unsqueeze(1)
        if self.expected_input_dims == 4 and encoder_in.ndim == 5 and encoder_in.shape[1] == 1:
            encoder_in = encoder_in[:, 0]
        if encoder_in.ndim != self.expected_input_dims:
            raise ValueError(
                f"Expected a {self.expected_input_dims}D {self.input_key} tensor, "
                f"got {tuple(encoder_in.shape)}"
            )

        # Match the August run: extract the entire batch in FP32, without autocast.
        encoder_output = self.encoder(encoder_in)
        initial_slots = self.initializer(batch_size=int(encoder_in.shape[0]))
        processor_output = self.processor(initial_slots, encoder_output["features"])
        slots = processor_output["state"]

        if slots.ndim == 4 and slots.shape[1] == 1:
            slots = slots[:, 0]
        if slots.ndim != 3:
            raise ValueError(f"Expected slots [B,K,D], got {tuple(slots.shape)}")
        return slots.float()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.microbatch_size <= 0 or images.shape[0] <= self.microbatch_size:
            return self._forward_chunk(images)
        return torch.cat(
            [
                self._forward_chunk(images[start : start + self.microbatch_size])
                for start in range(0, int(images.shape[0]), self.microbatch_size)
            ],
            dim=0,
        )


def load_frozen_slot_extractor(settings_path, checkpoint_path, *, device, microbatch_size=0):
    """Restore the frozen slot path directly from a trained DynaProto checkpoint."""
    # Historical settings include training-only fields removed from the current schema.
    config = OmegaConf.load(Path(settings_path))
    model_config = deepcopy(config.model)
    if model_config.get("model_variant", "default") != "default":
        raise ValueError("Set prediction expects a standard DynaProto slot model.")
    if not model_config.get("use_predictor", True):
        model_config.predictor = None
    # The loss and decoder are not used for probing. Keep model construction order,
    # but avoid requiring obsolete contrastive losses from historical settings.
    model_config.losses = {"mse": {"name": "MSELoss"}}
    model_config.loss_weights = None
    model_config.load_weights = None
    model_config.encoder.backbone.pretrained = False
    model_config.encoder.backbone.checkpoint_path = None
    model = models.build(model_config, config.optimizer, train_metrics=None, val_metrics=None)
    model.load_weights_from_checkpoint(
        str(checkpoint_path),
        module_mapping={
            "initializer": "initializer",
            "encoder": "encoder",
            "processor": "processor",
        },
    )
    extractor = FrozenSlotExtractor(model, microbatch_size=int(microbatch_size)).to(device)
    extractor.requires_grad_(False)
    return extractor.eval()


@torch.no_grad()
def extract_slots(slot_model, images: torch.Tensor) -> torch.Tensor:
    return slot_model(images)


@torch.no_grad()
def compute_xy_mean_std(
    loader: Iterable,
    *,
    device: torch.device,
    max_objects: int = 200000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    world_size, _, _ = _dist_info() if _is_dist() else (1, 0, 0)
    local_limit = int(max_objects if world_size <= 1 else max(1, max_objects // world_size))

    sum_xy = torch.zeros(2, dtype=torch.float64, device=device)
    sum_xy2 = torch.zeros(2, dtype=torch.float64, device=device)
    count = 0

    for _, targets in loader:
        for t in targets:
            xy = t["coords"]
            if not isinstance(xy, torch.Tensor):
                xy = torch.as_tensor(xy)
            if xy.numel() == 0:
                continue
            xy = xy.to(device=device, dtype=torch.float64)
            sum_xy += xy.sum(dim=0)
            sum_xy2 += (xy * xy).sum(dim=0)
            count += int(xy.shape[0])
            if count >= local_limit:
                break
        if count >= local_limit:
            break

    if _is_dist():
        t = torch.tensor([float(count)], dtype=torch.float64, device=device)
        dist.all_reduce(sum_xy, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_xy2, op=dist.ReduceOp.SUM)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        count = int(t.item())

    if count <= 0:
        mean = torch.tensor([0.5, 0.5], dtype=torch.float32, device=device)
        std = torch.tensor([0.2, 0.2], dtype=torch.float32, device=device)
        return mean, std

    mean64 = sum_xy / float(count)
    var64 = (sum_xy2 / float(count)) - (mean64 * mean64)
    std64 = torch.sqrt(var64.clamp_min(1e-12))
    mean = mean64.to(dtype=torch.float32)
    std = std64.to(dtype=torch.float32).clamp_min(1e-6)
    return mean, std


@torch.no_grad()
def evaluate_metrics(
    slot_model,
    probe,
    loader,
    mean_xy: torch.Tensor,
    std_xy: torch.Tensor,
    *,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
    max_batches: int = 0,
) -> Dict[str, float]:
    slot_model.eval()
    probe.eval()

    total_per_c = torch.zeros(num_classes, dtype=torch.long, device=device)
    top1_ok = torch.zeros(num_classes, dtype=torch.long, device=device)
    top5_ok = torch.zeros(num_classes, dtype=torch.long, device=device)

    # R2 aggregates: (n, sum_y, sum_y2, sse)
    r2_x = torch.zeros(4, dtype=torch.float64, device=device)
    r2_y = torch.zeros(4, dtype=torch.float64, device=device)
    image_counts = torch.zeros(2, dtype=torch.long, device=device)  # total, valid

    for bi, (imgs, targets) in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break

        # Skip empty-target samples early to avoid wasted forward.
        valid_idx = [
            i
            for i, t in enumerate(targets)
            if isinstance(t.get("classes", None), torch.Tensor) and t["classes"].numel() > 0
        ]
        image_counts[0] += len(targets)
        image_counts[1] += len(valid_idx)
        if not valid_idx:
            continue
        if len(valid_idx) != int(imgs.shape[0]):
            imgs = imgs[valid_idx]
            targets = [targets[i] for i in valid_idx]

        imgs = imgs.to(device)
        slots = extract_slots(slot_model, imgs)
        cls_b, xy_b_std = probe(slots)

        B = imgs.shape[0]
        for b in range(B):
            t = {
                "classes": targets[b]["classes"].to(device),
                "coords": targets[b]["coords"].to(device),
                "areas": targets[b].get("areas", torch.zeros(0, dtype=torch.long)).to(device),
            }
            tgt_cls = t["classes"]
            tgt_xy = t["coords"]
            if tgt_cls.numel() == 0:
                continue
            tgt_xy_std = (tgt_xy - mean_xy) / std_xy
            _, (row, col) = hungarian_match_and_loss(cls_b[b], xy_b_std[b], tgt_cls, tgt_xy_std)

            logits_m = cls_b[b][row]
            gt = tgt_cls[col]

            pred_top1 = torch.argmax(logits_m, dim=-1)
            pred_top5 = torch.topk(logits_m, k=min(5, num_classes), dim=-1).indices

            bc = torch.bincount(gt, minlength=num_classes)
            total_per_c += bc
            top1_ok += torch.bincount(gt[pred_top1 == gt], minlength=num_classes)
            is_top5 = pred_top5.eq(gt[:, None]).any(dim=1)
            top5_ok += torch.bincount(gt[is_top5], minlength=num_classes)

            pred_xy = xy_b_std[b][row] * std_xy + mean_xy
            gt_xy = tgt_xy[col]
            # x
            yt = gt_xy[:, 0].to(torch.float64)
            yp = pred_xy[:, 0].to(torch.float64)
            n = int(yt.numel())
            if n > 0:
                r2_x[0] += float(n)
                r2_x[1] += yt.sum()
                r2_x[2] += (yt * yt).sum()
                r2_x[3] += ((yt - yp) ** 2).sum()
            # y
            yt = gt_xy[:, 1].to(torch.float64)
            yp = pred_xy[:, 1].to(torch.float64)
            n = int(yt.numel())
            if n > 0:
                r2_y[0] += float(n)
                r2_y[1] += yt.sum()
                r2_y[2] += (yt * yt).sum()
                r2_y[3] += ((yt - yp) ** 2).sum()

    if _is_dist():
        dist.all_reduce(total_per_c, op=dist.ReduceOp.SUM)
        dist.all_reduce(top1_ok, op=dist.ReduceOp.SUM)
        dist.all_reduce(top5_ok, op=dist.ReduceOp.SUM)
        dist.all_reduce(r2_x, op=dist.ReduceOp.SUM)
        dist.all_reduce(r2_y, op=dist.ReduceOp.SUM)
        dist.all_reduce(image_counts, op=dist.ReduceOp.SUM)

    present = total_per_c > 0
    if bool(present.any().item()):
        acc1 = (top1_ok[present].to(torch.float64) / total_per_c[present].to(torch.float64)).mean()
        acc5 = (top5_ok[present].to(torch.float64) / total_per_c[present].to(torch.float64)).mean()
        top1_macro = float(acc1.item())
        top5_macro = float(acc5.item())
    else:
        top1_macro = float("nan")
        top5_macro = float("nan")

    def _r2_from_aggr(t: torch.Tensor) -> float:
        n = float(t[0].item())
        sum_y = float(t[1].item())
        sum_y2 = float(t[2].item())
        sse = float(t[3].item())
        if n <= 0:
            return float("nan")
        y_bar = sum_y / n
        sst = sum_y2 - n * (y_bar**2)
        if sst < 1e-12:
            return 0.0
        return float(1.0 - sse / sst)

    return {
        "num_images_total": int(image_counts[0].item()),
        "num_images_valid": int(image_counts[1].item()),
        "num_images_skipped": int((image_counts[0] - image_counts[1]).item()),
        "top1_macro": top1_macro,
        "top5_macro": top5_macro,
        "r2x": _r2_from_aggr(r2_x),
        "r2y": _r2_from_aggr(r2_y),
    }


def lr_at(step: int, base_lr: float = 1e-3, decay_every: int = 2000) -> float:
    return float(base_lr * (0.5 ** (step // decay_every)))


@torch.no_grad()
def eval_val_loss_sum_count(
    slot_model,
    probe,
    loader,
    mean_xy,
    std_xy,
    *,
    device: torch.device,
    max_batches: int,
) -> Tuple[float, int]:
    slot_model.eval()
    probe.eval()
    tot, n = 0.0, 0
    for bi, (imgs, targets) in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break

        valid_idx = [
            i
            for i, t in enumerate(targets)
            if isinstance(t.get("classes", None), torch.Tensor) and t["classes"].numel() > 0
        ]
        if not valid_idx:
            continue
        if len(valid_idx) != int(imgs.shape[0]):
            imgs = imgs[valid_idx]
            targets = [targets[i] for i in valid_idx]

        imgs = imgs.to(device)
        slots = extract_slots(slot_model, imgs)
        cls_b, xy_b_std = probe(slots)

        B = imgs.shape[0]
        for b in range(B):
            t = {
                "classes": targets[b]["classes"].to(device),
                "coords": targets[b]["coords"].to(device),
                "areas": targets[b].get("areas", torch.zeros(0, dtype=torch.long)).to(device),
            }
            tgt_cls = t["classes"]
            tgt_xy = t["coords"]
            if tgt_cls.numel() == 0:
                continue
            tgt_xy_std = (tgt_xy - mean_xy) / std_xy
            loss, _ = hungarian_match_and_loss(cls_b[b], xy_b_std[b], tgt_cls, tgt_xy_std)
            tot += float(loss.item())
            n += 1
    return tot, n


def train_probe(
    *,
    slot_model,
    probe,
    loader_train,
    loader_val,
    train_sampler: Optional[DistributedSampler],
    mean_xy: torch.Tensor,
    std_xy: torch.Tensor,
    device: torch.device,
    max_steps: int,
    log_every: int,
    val_every: int,
    val_batches: int,
    learning_rate: float,
    out_path: str,
):
    def _unwrap(m):
        return m.module if isinstance(m, torch.nn.parallel.DistributedDataParallel) else m

    slot_model.eval()
    for p in slot_model.parameters():
        p.requires_grad_(False)

    probe.train()
    opt = torch.optim.Adam(_unwrap(probe).parameters(), lr=float(learning_rate))

    best_val = float("inf")
    train_iter = iter(loader_train)
    steps_per_epoch = max(1, len(loader_train))
    if len(loader_train) == 0:
        raise ValueError("The probe training set is empty.")
    if max_steps <= 0 or val_every <= 0 or log_every <= 0:
        raise ValueError("max_steps, val_every and log_every must be positive.")
    if _is_main():
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for step in range(max_steps):
        try:
            imgs, targets = next(train_iter)
        except StopIteration:
            if train_sampler is not None:
                train_sampler.set_epoch(step // steps_per_epoch + 1)
            train_iter = iter(loader_train)
            imgs, targets = next(train_iter)

        valid_idx = [
            i
            for i, target in enumerate(targets)
            if isinstance(target.get("classes"), torch.Tensor) and target["classes"].numel() > 0
        ]
        active_ranks = torch.tensor(int(bool(valid_idx)), device=device)
        if _is_dist():
            dist.all_reduce(active_ranks, op=dist.ReduceOp.SUM)
        loss = None
        if active_ranks.item() > 0:
            # Every rank participates in DDP, including a rank with no visible targets.
            imgs = imgs[valid_idx] if valid_idx else imgs[:1]
            targets = [targets[i] for i in valid_idx]
            imgs = imgs.to(device)
            for param_group in opt.param_groups:
                param_group["lr"] = lr_at(step, base_lr=float(learning_rate))
            with torch.no_grad():
                slots = extract_slots(slot_model, imgs)
            cls_b, xy_b_std = probe(slots)
            losses: List[torch.Tensor] = []
            for b, target in enumerate(targets):
                target = {
                    "classes": target["classes"].to(device),
                    "coords": target["coords"].to(device),
                }
                tgt_xy_std = (target["coords"] - mean_xy) / std_xy
                image_loss, _ = hungarian_match_and_loss(
                    cls_b[b], xy_b_std[b], target["classes"], tgt_xy_std
                )
                losses.append(image_loss)
            if losses:
                loss = torch.stack(losses).mean()
                if _is_dist():
                    loss = loss * (dist.get_world_size() / active_ranks.item())
            else:
                loss = (cls_b.sum() + xy_b_std.sum()) * 0.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        if (step + 1) % log_every == 0 and _is_main():
            loss_value = float(loss.item()) if loss is not None else 0.0
            print(
                f"[step {step+1:05d}] train_loss={loss_value:.4f} "
                f"lr={opt.param_groups[0]['lr']:.6g}"
            )

        if (step + 1) % val_every == 0 or step + 1 == max_steps:
            val_sum, val_n = eval_val_loss_sum_count(
                slot_model,
                _unwrap(probe),
                loader_val,
                mean_xy,
                std_xy,
                device=device,
                max_batches=val_batches,
            )
            if _is_dist():
                counts = torch.tensor([val_sum, float(val_n)], device=device)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                val_sum, val_n = float(counts[0].item()), int(counts[1].item())
            val_loss = val_sum / val_n if val_n else float("inf")
            if _is_main():
                print(f"[step {step+1:05d}] val_loss={val_loss:.4f} best_val={best_val:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                if _is_main():
                    torch.save(
                        {
                            "probe": _unwrap(probe).state_dict(),
                            "mean_xy": mean_xy.detach().cpu(),
                            "std_xy": std_xy.detach().cpu(),
                        },
                        out_path,
                    )
                    print(f"  -> saved best to {out_path}")
            probe.train()
    if not math.isfinite(best_val):
        raise RuntimeError(
            "No finite validation loss; check visible validation objects and targets."
        )


def _maybe_subset(ids: List[int], n: int) -> List[int]:
    if n is None or int(n) <= 0 or int(n) >= len(ids):
        return ids
    return ids[: int(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO set prediction probing using DynaProto slots")
    parser.add_argument("--settings", required=True, help="DynaProto settings.yaml")
    parser.add_argument("--ckpt", required=True, help="DynaProto Lightning checkpoint (.ckpt)")
    parser.add_argument(
        "--coco_root", required=True, help="COCO root containing images/ and annotations/"
    )
    parser.add_argument("--year", default="2017")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--train_split", default="train", choices=["train", "val"])
    parser.add_argument("--val_split", default="train", choices=["train", "val"])
    parser.add_argument("--test_split", default="val", choices=["train", "val"])
    parser.add_argument("--train_size", type=int, default=10000)
    parser.add_argument("--val_size", type=int, default=1000)
    parser.add_argument("--test_size", type=int, default=0, help="0 uses the complete test split")

    # object selection
    parser.add_argument(
        "--take_topk", type=int, default=0, help="Keep largest-k objects; 0 disables"
    )
    parser.add_argument("--all_objects", action="store_true", help="Disable take_topk")
    parser.add_argument("--allobj", action="store_true", help="Alias for --all_objects")
    parser.add_argument(
        "--cap_to_K",
        type=int,
        default=0,
        help=(
            "Cap objects per image BEFORE matching (by area). 0 disables. "
            "Note: the model predicts K slots; if an image has N objects and N>K, "
            "Hungarian matching will "
            "match only min(N,K) pairs."
        ),
    )
    parser.add_argument("--ignore_overlaps", type=int, default=1)
    parser.add_argument("--min_area", type=int, default=1)

    # dataloading
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Global batch size across all DDP ranks; must be divisible by WORLD_SIZE",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--slot_microbatch",
        type=int,
        default=0,
        help="Frozen encoder microbatch size; 0 uses the whole per-rank batch (August default)",
    )

    # probe
    parser.add_argument("--probe_type", choices=["linear", "mlp"], default="mlp")
    parser.add_argument("--probe_hidden", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=15000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--val_every", type=int, default=200)
    parser.add_argument("--val_batches", type=int, default=0)
    parser.add_argument("--test_batches", type=int, default=0, help="0 evaluates every test batch")
    parser.add_argument("--out", default="probe_best_coco.pth")

    args = parser.parse_args()

    device = torch.device(args.device)
    device = _setup_distributed(device)
    world_size, rank, local_rank = _dist_info() if _is_dist() else (1, 0, 0)
    global_batch_size = int(args.batch_size)
    per_rank_batch_size = _per_rank_batch_size(global_batch_size, world_size)
    if _is_main():
        print(f"probe_config={vars(args)}")
        print(
            f"batch_size_global={global_batch_size} "
            f"batch_size_per_rank={per_rank_batch_size} world_size={world_size}"
        )

    # Important: keep train/val image-id selection identical across ranks.
    # Use a rank-independent RNG for dataset subsampling; use rank-offset seeds for everything else.
    data_seed = int(args.seed)
    seed = int(args.seed) + int(rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = load_frozen_slot_extractor(
        args.settings, args.ckpt, device=device, microbatch_size=int(args.slot_microbatch)
    )

    take_topk = 0 if (bool(args.all_objects) or bool(args.allobj)) else int(args.take_topk)
    cap_to_K = int(args.cap_to_K)

    # The held-out 1k validation images come from the same COCO train pool as the 10k probe set.
    coco_train = COCO(
        os.path.join(args.coco_root, "annotations", f"instances_{args.train_split}{args.year}.json")
    )
    train_ids_all = sorted(list(coco_train.imgs.keys()))
    rng = random.Random(data_seed)
    rng.shuffle(train_ids_all)
    if int(args.train_size) <= 0 or int(args.val_size) <= 0:
        raise ValueError("--train_size and --val_size must both be positive")
    if args.val_split == args.train_split:
        required = int(args.train_size) + int(args.val_size)
        if required > len(train_ids_all):
            raise ValueError(
                f"Requested {required} train/validation images, only {len(train_ids_all)} available"
            )
        train_ids = train_ids_all[: int(args.train_size)]
        val_ids = train_ids_all[int(args.train_size) : required]
        coco_val = coco_train
    else:
        train_ids = _maybe_subset(train_ids_all, int(args.train_size))
        coco_val = COCO(
            os.path.join(
                args.coco_root, "annotations", f"instances_{args.val_split}{args.year}.json"
            )
        )
        val_ids_all = sorted(list(coco_val.imgs.keys()))
        rng_val = random.Random(data_seed + 1)
        rng_val.shuffle(val_ids_all)
        val_ids = _maybe_subset(val_ids_all, int(args.val_size))

    coco_test = COCO(
        os.path.join(args.coco_root, "annotations", f"instances_{args.test_split}{args.year}.json")
    )
    test_ids_all = sorted(list(coco_test.imgs.keys()))
    rng_test = random.Random(data_seed + 1)
    rng_test.shuffle(test_ids_all)
    test_ids = _maybe_subset(test_ids_all, int(args.test_size))

    ds_train = COCOPropertyDataset(
        coco_root=args.coco_root,
        split=args.train_split,
        year=args.year,
        image_size=args.image_size,
        img_ids=train_ids,
        take_topk=take_topk,
        cap_to_K=cap_to_K,
        ignore_overlaps=bool(int(args.ignore_overlaps)),
        min_area=args.min_area,
        retry=20,
        coco=coco_train,
    )
    ds_val = COCOPropertyDataset(
        coco_root=args.coco_root,
        split=args.val_split,
        year=args.year,
        image_size=args.image_size,
        img_ids=val_ids,
        take_topk=take_topk,
        cap_to_K=cap_to_K,
        ignore_overlaps=bool(int(args.ignore_overlaps)),
        min_area=args.min_area,
        retry=1,
        coco=coco_val,
    )
    ds_test = COCOPropertyDataset(
        coco_root=args.coco_root,
        split=args.test_split,
        year=args.year,
        image_size=args.image_size,
        img_ids=test_ids,
        take_topk=take_topk,
        cap_to_K=cap_to_K,
        ignore_overlaps=bool(int(args.ignore_overlaps)),
        min_area=args.min_area,
        retry=1,
        coco=coco_test,
    )
    if _is_main():
        print(
            f"dataset_sizes train={len(ds_train)} "
            f"probe_val={len(ds_val)} final_val={len(ds_test)}"
        )

    train_sampler = None
    val_sampler = None
    test_sampler = None
    if _is_dist():
        train_sampler = DistributedSampler(ds_train, shuffle=True, drop_last=False)
        val_sampler = DistributedEvalSampler(ds_val)
        test_sampler = DistributedEvalSampler(ds_test)

    loader_train = DataLoader(
        ds_train,
        batch_size=per_rank_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(args.num_workers),
        pin_memory=True,
        collate_fn=collate_varlen,
        drop_last=False,
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=per_rank_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=max(1, int(args.num_workers) // 2),
        pin_memory=True,
        collate_fn=collate_varlen,
        drop_last=False,
    )
    loader_test = DataLoader(
        ds_test,
        batch_size=per_rank_batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=max(1, int(args.num_workers) // 2),
        pin_memory=True,
        collate_fn=collate_varlen,
        drop_last=False,
    )

    if _is_main():
        print("Computing xy mean/std...")
    mean_xy, std_xy = compute_xy_mean_std(loader_train, device=device, max_objects=200000)
    if _is_main():
        print(f"mean_xy={mean_xy.detach().cpu().tolist()} std_xy={std_xy.detach().cpu().tolist()}")

    # infer slot dim
    with torch.no_grad():
        # Preserve the original DataLoader iteration before probe initialization:
        # constructing an iterator consumes a torch RNG seed even without shuffling.
        x0, _ = next(iter(loader_test))
        x0 = x0.to(device)
        slots0 = extract_slots(model, x0)
        slot_dim = int(slots0.shape[-1])
        num_slots = int(slots0.shape[-2])
    if _is_main():
        print(f"slot_dim={slot_dim} num_slots={num_slots}")
        if cap_to_K > 0 and cap_to_K > num_slots:
            print(f"[warn] cap_to_K={cap_to_K} > num_slots={num_slots}; consider lowering cap_to_K")

    if args.probe_type == "linear":
        probe: nn.Module = LinearProbe(slot_dim, num_classes=NUM_CLASSES).to(device)
    else:
        probe = MLPProbe(slot_dim, num_classes=NUM_CLASSES, hidden=int(args.probe_hidden)).to(device)

    if _is_dist():
        ddp_kwargs = {}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [int(local_rank)]
            ddp_kwargs["output_device"] = int(local_rank)
        probe = DDP(probe, **ddp_kwargs)

    if _is_main():
        print("Training probe...")
    train_probe(
        slot_model=model,
        probe=probe,
        loader_train=loader_train,
        loader_val=loader_val,
        train_sampler=train_sampler,
        mean_xy=mean_xy,
        std_xy=std_xy,
        device=device,
        max_steps=int(args.max_steps),
        log_every=int(args.log_every),
        val_every=int(args.val_every),
        val_batches=int(args.val_batches),
        learning_rate=float(args.learning_rate),
        out_path=str(args.out),
    )
    if _is_dist():
        dist.barrier()

    if _is_main():
        print("Loading best probe and evaluating on the COCO validation benchmark...")
    ckpt = torch.load(args.out, map_location="cpu")
    if isinstance(probe, DDP):
        probe.module.load_state_dict(ckpt["probe"])
    else:
        probe.load_state_dict(ckpt["probe"])
    mean_xy = ckpt["mean_xy"].to(device)
    std_xy = ckpt["std_xy"].to(device)

    metrics = evaluate_metrics(
        model,
        probe.module if isinstance(probe, DDP) else probe,
        loader_test,
        mean_xy,
        std_xy,
        device=device,
        num_classes=NUM_CLASSES,
        max_batches=int(args.test_batches),
    )
    if _is_main():
        print("=== TEST METRICS (COCO val2017) ===")
        for k, v in metrics.items():
            print(f"{k}: {v}")

    if _is_dist() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
