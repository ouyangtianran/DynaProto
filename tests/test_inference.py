import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from dynaproto import inference
from dynaproto.data import transforms
from dynaproto.visualizations import mix_inputs_with_masks


@pytest.mark.parametrize("use_movi_normalization", [False, True])
@pytest.mark.parametrize("crop_type", [None, "central", "short_side_resize_central"])
def test_video_preparation_matches_validation(monkeypatch, crop_type, use_movi_normalization):
    raw = torch.randint(0, 256, (5, 18, 30, 3), dtype=torch.uint8)
    config = OmegaConf.create(
        {
            "name": "movi_val",
            "type": "video",
            "input_size": 14,
            "crop_type": crop_type,
            "num_classes": 24,
            "use_movi_normalization": use_movi_normalization,
        }
    )
    monkeypatch.setattr(
        inference, "read_video", lambda *args, **kwargs: (raw, None, {"video_fps": 24})
    )
    inputs = inference.prepare_video("unused.mp4", config)
    expected = transforms.build(config)["video"](raw.numpy())
    torch.testing.assert_close(inputs["video"][0], expected, rtol=0, atol=0)
    assert inputs["video"].shape == (1, 5, 3, 14, 14)
    assert inputs["video_visualization"].shape == (1, 3, 5, 14, 14)
    assert inputs["video_fps"] == 24
    transform_list = transforms.build(config)["video"].transforms
    unnormalized = raw.numpy()
    for transform in transform_list:
        if not isinstance(transform, transforms.Normalize):
            unnormalized = transform(unnormalized)
    torch.testing.assert_close(
        inputs["video_visualization"][0].permute(1, 0, 2, 3), unnormalized, rtol=0, atol=2e-7
    )


def test_visualization_handles_full_slot_capacity_and_actual_resolution():
    n_slots, height, width = 20, 18, 30
    video = torch.ones(1, 3, 2, height, width)
    masks = torch.zeros(1, 2, n_slots, 9)
    masks[:, :, -1] = 1
    frames = mix_inputs_with_masks({"video_visualization": video}, {"decoder": {"masks": masks}})
    assert len(frames) == 2
    assert frames[0].shape == (4 * (height + 2) - 2, 6 * (width + 2) - 2, 3)
    assert frames[0].dtype == np.uint8
    np.testing.assert_array_equal(frames[0][:height, :width], 255)
    last_row, last_column = divmod(n_slots, 6)
    last_slot = frames[0][
        last_row * (height + 2) : last_row * (height + 2) + height,
        last_column * (width + 2) : last_column * (width + 2) + width,
    ]
    np.testing.assert_array_equal(last_slot, 255)


def test_prepare_video_rejects_empty_input(monkeypatch):
    monkeypatch.setattr(
        inference, "read_video", lambda *args, **kwargs: (torch.empty(0, 18, 30, 3), None, {})
    )
    with pytest.raises(ValueError, match="nonempty RGB video"):
        inference.prepare_video("empty.mp4", None)
