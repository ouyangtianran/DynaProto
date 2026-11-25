"""Checks for frozen-slot COCO probes and their checkpoint interface."""

import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

pytest.importorskip("pycocotools")

from set_prediction import set_prediction_coco as prediction  # noqa: E402


def test_hungarian_matching_is_invariant_to_slot_and_target_order():
    logits = torch.tensor([[7.0, -3.0, -4.0], [-3.0, 7.0, -4.0], [-4.0, -3.0, 7.0]])
    coords = torch.tensor([[0.1, 0.3], [0.5, 0.8], [0.9, 0.2]])
    classes = torch.tensor([2, 0])
    target_coords = coords[classes].clone()
    logits.requires_grad_()
    coords.requires_grad_()
    loss, (rows, columns) = prediction.hungarian_match_and_loss(
        logits, coords, classes, target_coords
    )
    torch.testing.assert_close(logits[rows].argmax(-1), classes[columns])
    torch.testing.assert_close(coords[rows], target_coords[columns])
    permuted_loss, _ = prediction.hungarian_match_and_loss(
        logits[[1, 2, 0]], coords[[1, 2, 0]], classes.flip(0), target_coords.flip(0)
    )
    torch.testing.assert_close(loss, permuted_loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert torch.isfinite(coords.grad).all()


def test_property_targets_ignore_overlap_and_keep_largest_instances():
    instances = torch.zeros(4, 6, dtype=torch.long)
    classes = torch.zeros_like(instances)
    instances[1:3, :2] = 1
    classes[1:3, :2] = 1
    instances[:2, 4:] = 2
    classes[:2, 4:] = 3
    ignore = torch.zeros_like(instances)
    ignore[1, 0] = 1
    kwargs = dict(take_topk=0, cap_to_K=0, ignore_overlaps=True, min_area=1)
    targets = prediction.masks_to_properties(instances, classes, ignore, **kwargs)
    assert targets.classes.tolist() == [2, 0]
    assert targets.areas.tolist() == [4, 3]
    torch.testing.assert_close(targets.coords, torch.tensor([[0.9, 1.0 / 6], [2.0 / 15, 5.0 / 9]]))
    kwargs["cap_to_K"] = 1
    capped = prediction.masks_to_properties(instances, classes, ignore, **kwargs)
    assert capped.classes.tolist() == [2]
    assert (
        prediction.masks_to_properties(instances, classes, torch.ones_like(ignore), **kwargs) is None
    )


def test_center_crop_keeps_image_and_object_coordinates_aligned():
    instances = np.zeros((224, 448), dtype=np.uint8)
    instances[80:144, 20:80] = 1
    instances[80:144, 160:192] = 2
    classes = np.where(instances > 0, 1, 0).astype(np.uint8)
    image, cropped, cropped_classes, ignored = prediction.deterministic_transform(
        Image.fromarray(np.zeros((224, 448, 3), dtype=np.uint8)),
        Image.fromarray(instances),
        Image.fromarray(classes),
        Image.fromarray(np.zeros_like(instances)),
        image_size=224,
    )
    assert image.shape == (3, 224, 224)
    targets = prediction.masks_to_properties(
        cropped,
        cropped_classes,
        ignored,
        take_topk=0,
        cap_to_K=0,
        ignore_overlaps=True,
        min_area=1,
    )
    assert targets.classes.tolist() == [0]
    assert targets.areas.tolist() == [64 * 32]
    torch.testing.assert_close(targets.coords, torch.tensor([[63.5 / 223, 111.5 / 223]]))


class IdentityProbe(nn.Module):
    def forward(self, slots):
        return slots[..., :4], slots[..., 4:]


def _perfect_batch(indices):
    images, targets = [], []
    for index in indices:
        category = index % 4
        xy = torch.tensor([0.1 + 0.13 * index, 0.8 - 0.11 * index])
        logits = torch.full((4,), -10.0)
        logits[category] = 10.0
        images.append(torch.cat([logits, xy]).unsqueeze(0))
        targets.append(
            {
                "classes": torch.tensor([category]),
                "coords": xy.unsqueeze(0),
                "areas": torch.tensor([1]),
            }
        )
    return torch.stack(images), targets


def test_metrics_match_perfect_predictions_across_uneven_batches():
    loader = [_perfect_batch([0, 1]), _perfect_batch([2, 3]), _perfect_batch([4])]
    metrics = prediction.evaluate_metrics(
        nn.Identity(),
        IdentityProbe(),
        loader,
        torch.zeros(2),
        torch.ones(2),
        device=torch.device("cpu"),
        num_classes=4,
        max_batches=0,
    )
    assert metrics == {
        "num_images_total": 5,
        "num_images_valid": 5,
        "num_images_skipped": 0,
        "top1_macro": 1.0,
        "top5_macro": 1.0,
        "r2x": 1.0,
        "r2y": 1.0,
    }


def _more_objects_than_slots():
    logits = torch.tensor([[4.0, -4.0, -4.0, -4.0], [-4.0, -4.0, 4.0, -4.0]])
    coords = torch.tensor([[0.1, 0.1], [0.9, 0.9]])
    images = torch.cat([logits, coords], dim=-1).unsqueeze(0)
    target = {
        "classes": torch.tensor([0, 1, 2]),
        "coords": torch.tensor([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]),
        "areas": torch.tensor([100, 50, 1]),
    }
    return images, [target]


def test_matching_keeps_small_objects_when_targets_outnumber_slots():
    # The smallest object is predicted exactly; the middle-sized object has no matching slot.
    loader = [_more_objects_than_slots()]
    device = torch.device("cpu")
    mean, std = torch.zeros(2), torch.ones(2)
    metrics = prediction.evaluate_metrics(
        nn.Identity(),
        IdentityProbe(),
        loader,
        mean,
        std,
        device=device,
        num_classes=4,
        max_batches=0,
    )
    assert metrics["top1_macro"] == metrics["r2x"] == metrics["r2y"] == 1.0
    val_sum, val_count = prediction.eval_val_loss_sum_count(
        nn.Identity(),
        IdentityProbe(),
        loader,
        mean,
        std,
        device=device,
        max_batches=0,
    )
    assert val_count == 1
    assert val_sum < 0.002


def test_training_supervises_small_matched_objects_instead_of_largest_k(tmp_path):
    images, targets = _more_objects_than_slots()
    slots = torch.eye(2).unsqueeze(0)
    probe = prediction.LinearProbe(2, num_classes=4)
    with torch.no_grad():
        probe.cls.weight.copy_(images[0, :, :4].T)
        probe.cls.bias.zero_()
        probe.xy.weight.copy_(images[0, :, 4:].T)
        probe.xy.bias.zero_()
    initial_small_object_weight = float(probe.cls.weight[2, 1].item())
    prediction.train_probe(
        slot_model=nn.Identity(),
        probe=probe,
        loader_train=[(slots, targets)],
        loader_val=[(slots, targets)],
        train_sampler=None,
        mean_xy=torch.zeros(2),
        std_xy=torch.ones(2),
        device=torch.device("cpu"),
        max_steps=1,
        log_every=1,
        val_every=1,
        val_batches=0,
        learning_rate=1e-3,
        out_path=str(tmp_path / "probe.pth"),
    )
    assert probe.cls.weight[2, 1].item() > initial_small_object_weight


def test_metrics_count_empty_images_without_replacing_them():
    images, targets = _perfect_batch([0, 1])
    targets[1] = {
        "classes": torch.empty(0, dtype=torch.long),
        "coords": torch.empty(0, 2),
        "areas": torch.empty(0, dtype=torch.long),
    }
    metrics = prediction.evaluate_metrics(
        nn.Identity(),
        IdentityProbe(),
        [(images, targets)],
        torch.zeros(2),
        torch.ones(2),
        device=torch.device("cpu"),
        num_classes=4,
        max_batches=0,
    )
    assert metrics["num_images_total"] == 2
    assert metrics["num_images_valid"] == metrics["num_images_skipped"] == 1
    assert metrics["top1_macro"] == 1.0


def test_training_dataset_retries_images_with_no_visible_objects(tmp_path):
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    images = tmp_path / "train2017"
    images.mkdir()
    for index, color in [(1, 0), (2, 255)]:
        Image.fromarray(np.full((224, 448, 3), color, dtype=np.uint8)).save(images / f"{index}.png")
    (annotations / "instances_train2017.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": index, "file_name": f"{index}.png", "height": 224, "width": 448}
                    for index in (1, 2)
                ],
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [
                    {
                        "id": index,
                        "image_id": index,
                        "category_id": 1,
                        "iscrowd": 0,
                        "area": width * 64,
                        "bbox": [left, 80, width, 64],
                        "segmentation": [[left, 80, left + width, 80, left + width, 144, left, 144]],
                    }
                    for index, left, width in [(1, 20, 60), (2, 160, 32)]
                ],
            }
        )
    )
    kwargs = dict(
        coco_root=str(tmp_path),
        split="train",
        year="2017",
        image_size=224,
        img_ids=[1, 2],
        take_topk=0,
        cap_to_K=0,
        ignore_overlaps=True,
        min_area=1,
    )
    train = prediction.COCOPropertyDataset(**kwargs, retry=20)
    validation = prediction.COCOPropertyDataset(**kwargs, retry=1)
    train_image, train_target = train[0]
    expected_image, expected_target = train[1]
    validation_image, validation_target = validation[0]
    torch.testing.assert_close(train_image, expected_image)
    torch.testing.assert_close(train_target["coords"], expected_target["coords"])
    assert train_target["classes"].tolist() == [0]
    assert validation_target["classes"].numel() == 0
    assert not torch.equal(validation_image, expected_image)


@pytest.mark.parametrize("world_size,per_rank", [(1, 64), (2, 32), (4, 16)])
def test_global_batch_size_is_preserved_across_gpu_counts(world_size, per_rank):
    assert prediction._per_rank_batch_size(64, world_size) == per_rank


@pytest.mark.parametrize("global_batch,world_size", [(0, 1), (64, 0), (64, 3)])
def test_invalid_global_batch_sizes_fail_before_training(global_batch, world_size):
    with pytest.raises(ValueError):
        prediction._per_rank_batch_size(global_batch, world_size)


def test_default_frozen_extractor_uses_one_fp32_batch_without_autocast(monkeypatch):
    batches = []

    class Encoder(nn.Module):
        def forward(self, images):
            batches.append((len(images), images.dtype))
            return {"features": images.mean(dim=(-2, -1))}

    class Initializer(nn.Module):
        def forward(self, batch_size):
            return torch.zeros(batch_size, 2, 3)

    class Processor(nn.Module):
        def forward(self, initial, features):
            return {"state": features.unsqueeze(-2) + initial.unsqueeze(1)}

    def reject_autocast(*args, **kwargs):
        raise AssertionError("The August slot extractor must not enable mixed precision.")

    monkeypatch.setattr(torch.cuda.amp, "autocast", reject_autocast)
    model = nn.Module()
    model.encoder, model.initializer, model.processor = Encoder(), Initializer(), Processor()
    model.input_key, model.expected_input_dims = "video", 5
    extractor = prediction.FrozenSlotExtractor(model).eval()
    images = torch.randn(20, 3, 4, 4)
    slots = prediction.extract_slots(extractor, images)
    assert batches == [(20, torch.float32)]
    assert slots.dtype == torch.float32
    torch.testing.assert_close(slots[:, 0], images.mean(dim=(-2, -1)))
    torch.testing.assert_close(slots[:, 1], slots[:, 0])


def test_main_preserves_august_image_selection_and_training_retries(monkeypatch):
    datasets = []

    class FakeCOCO:
        def __init__(self, path):
            ids = [6, 1, 8, 3, 7, 2, 5, 4] if "instances_train" in path else [13, 10, 12, 11]
            self.imgs = {image_id: {} for image_id in ids}
            # Images without annotations still belong to the original sampling pool.
            self.anns = {
                image_id: {"image_id": image_id, "category_id": 1, "area": 1, "iscrowd": 0}
                for image_id in ids[:3]
            }

    class FakeDataset(torch.utils.data.Dataset):
        def __init__(self, **kwargs):
            self.ids = kwargs["img_ids"]
            datasets.append(kwargs)

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, index):
            return torch.zeros(2, 3), {
                "classes": torch.tensor([0]),
                "coords": torch.tensor([[0.5, 0.5]]),
                "areas": torch.tensor([1]),
            }

    class ProbeStarted(Exception):
        pass

    def stop_at_training(**kwargs):
        raise ProbeStarted

    def loader_without_workers(*args, **kwargs):
        kwargs["num_workers"] = 0
        return torch.utils.data.DataLoader(*args, **kwargs)

    monkeypatch.setattr(prediction, "COCO", FakeCOCO)
    monkeypatch.setattr(prediction, "COCOPropertyDataset", FakeDataset)
    monkeypatch.setattr(prediction, "DataLoader", loader_without_workers)
    monkeypatch.setattr(prediction, "load_frozen_slot_extractor", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(prediction, "train_probe", stop_at_training)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "set_prediction_coco.py",
            "--settings",
            "settings.yaml",
            "--ckpt",
            "model.ckpt",
            "--coco_root",
            "/unused",
            "--device",
            "cpu",
            "--train_size",
            "2",
            "--val_size",
            "1",
            "--num_workers",
            "0",
            "--allobj",
        ],
    )
    with pytest.raises(ProbeStarted):
        prediction.main()
    expected_train = list(range(1, 9))
    random.Random(123).shuffle(expected_train)
    expected_test = list(range(10, 14))
    random.Random(124).shuffle(expected_test)
    assert datasets[0]["img_ids"] == expected_train[:2]
    assert datasets[1]["img_ids"] == expected_train[2:3]
    assert datasets[2]["img_ids"] == expected_test
    assert [dataset["retry"] for dataset in datasets] == [20, 1, 1]


@pytest.mark.parametrize("size,world_size", [(5, 2), (2, 4), (0, 3)])
def test_distributed_eval_sampler_covers_each_image_once(size, world_size):
    assigned = []
    for rank in range(world_size):
        sampler = prediction.DistributedEvalSampler(
            list(range(size)), num_replicas=world_size, rank=rank
        )
        local = list(sampler)
        assert len(local) == len(sampler)
        assigned.extend(local)
    assert sorted(assigned) == list(range(size))


class TinySlotModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(3))

    def forward(self, images):
        return images @ self.weight


def test_short_probe_training_saves_checkpoint_and_keeps_slots_frozen(tmp_path):
    torch.manual_seed(149)
    model = TinySlotModel()
    probe = prediction.LinearProbe(3, num_classes=4)
    original_slots = model.weight.detach().clone()
    original_probe = {key: value.clone() for key, value in probe.state_dict().items()}
    images = torch.randn(2, 2, 3)
    targets = [
        {"classes": torch.tensor([1]), "coords": torch.tensor([[0.2, 0.8]])},
        {"classes": torch.tensor([3]), "coords": torch.tensor([[0.7, 0.3]])},
    ]
    output = tmp_path / "probe.pth"
    prediction.train_probe(
        slot_model=model,
        probe=probe,
        loader_train=[(images, targets)],
        loader_val=[(images, targets)],
        train_sampler=None,
        mean_xy=torch.zeros(2),
        std_xy=torch.ones(2),
        device=torch.device("cpu"),
        max_steps=2,
        log_every=10,
        val_every=20,
        val_batches=0,
        learning_rate=1e-3,
        out_path=str(output),
    )
    torch.testing.assert_close(model.weight, original_slots, rtol=0, atol=0)
    assert model.weight.grad is None
    assert not model.weight.requires_grad
    assert any(
        not torch.equal(value, original_probe[key]) for key, value in probe.state_dict().items()
    )
    checkpoint = torch.load(output, map_location="cpu")
    assert set(checkpoint) >= {"probe", "mean_xy", "std_xy"}
    restored = prediction.LinearProbe(3, num_classes=4)
    restored.load_state_dict(checkpoint["probe"], strict=True)
    torch.testing.assert_close(restored(images)[0], probe(images)[0])


DISTRIBUTED_WORKER = textwrap.dedent(
    r"""
    import datetime
    import os
    from pathlib import Path
    import sys

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel as DDP

    from set_prediction import set_prediction_coco as prediction
    from tests.test_set_prediction import TinySlotModel, IdentityProbe, _perfect_batch

    directory, rank = Path(sys.argv[1]), int(sys.argv[2])
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(directory / "store").as_uri(), rank=rank, world_size=2,
        timeout=datetime.timedelta(seconds=45),
    )
    torch.manual_seed(491)
    model = TinySlotModel()
    original_weight = model.weight.detach().clone()
    probe = prediction.LinearProbe(3, num_classes=4)
    expected = prediction.LinearProbe(3, num_classes=4)
    expected.load_state_dict(probe.state_dict())
    images = torch.tensor([[[0.2, 0.8, 0.1], [0.9, 0.3, 0.7]]])
    target = {"classes": torch.tensor([2]), "coords": torch.tensor([[0.3, 0.6]])}
    empty_target = {"classes": torch.empty(0, dtype=torch.long), "coords": torch.empty(0, 2)}

    # Compare against the same two optimizer steps using only the valid sample.
    optimizer = torch.optim.Adam(expected.parameters(), lr=1e-3)
    for _ in range(2):
        cls, xy = expected(images)
        loss, _ = prediction.hungarian_match_and_loss(
            cls[0], xy[0], target["classes"], target["coords"]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    probe = DDP(probe)
    train = [(images, [empty_target if rank == 0 else target])]
    validation = [] if rank == 0 else [(images, [target])]
    prediction.train_probe(
        slot_model=model, probe=probe, loader_train=train, loader_val=validation,
        train_sampler=None, mean_xy=torch.zeros(2), std_xy=torch.ones(2),
        device=torch.device("cpu"), max_steps=2, log_every=10, val_every=20,
        val_batches=0, learning_rate=1e-3, out_path=str(directory / "probe.pth"),
    )
    torch.testing.assert_close(model.weight, original_weight, rtol=0, atol=0)
    assert model.weight.grad is None
    for name, value in probe.module.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=1e-5, atol=1e-6)

    # Metrics must remain exact both with uneven batches and with an empty rank.
    for size in (5, 1):
        sampler = prediction.DistributedEvalSampler(list(range(size)))
        indices = list(sampler)
        loader = [_perfect_batch(indices)] if indices else []
        metrics = prediction.evaluate_metrics(
            nn.Identity(), IdentityProbe(), loader, torch.zeros(2), torch.ones(2),
            device=torch.device("cpu"), num_classes=4, max_batches=0,
        )
        assert metrics["top1_macro"] == metrics["top5_macro"] == 1.0
        assert metrics["r2x"] == metrics["r2y"] == (1.0 if size > 1 else 0.0)
        assert metrics["num_images_total"] == metrics["num_images_valid"] == size
        assert metrics["num_images_skipped"] == 0
    dist.destroy_process_group()
    """
)


def test_distributed_probe_handles_empty_rank_and_uneven_evaluation(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment.update(
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(project_root),
        TMPDIR=str(tmp_path),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    processes = []
    try:
        for rank in range(2):
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-c", DISTRIBUTED_WORKER, str(tmp_path), str(rank)],
                    cwd=project_root,
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for process in processes:
            stdout, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stdout + stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()
    assert (tmp_path / "probe.pth").is_file()


def test_frozen_extractor_loads_mainline_checkpoint_and_preserves_microbatches():
    settings = os.environ.get("DYNAPROTO_REFERENCE_SETTINGS")
    checkpoint = os.environ.get("DYNAPROTO_CHECKPOINT")
    if not settings or not checkpoint:
        pytest.skip("Set DYNAPROTO_REFERENCE_SETTINGS and DYNAPROTO_CHECKPOINT")
    assert Path(settings).is_file() and Path(checkpoint).is_file()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = prediction.load_frozen_slot_extractor(
            settings, checkpoint, device=torch.device("cpu"), microbatch_size=1
        )
        assert not model.training
        assert all(not parameter.requires_grad for parameter in model.parameters())
        generator = torch.Generator().manual_seed(391)
        images = torch.randn(2, 3, 518, 518, generator=generator)
        with torch.no_grad():
            actual = prediction.extract_slots(model, images)
            features = model.encoder(images.unsqueeze(1))["features"]
            initial = model.initializer(batch_size=2)
            expected = model.processor(initial, features)["state"][:, 0].float()
        assert actual.shape == (2, 20, 64)
        assert not actual.requires_grad
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    finally:
        torch.set_num_threads(previous_threads)
