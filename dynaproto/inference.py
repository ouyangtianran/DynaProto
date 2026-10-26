"""Run a trained DynaProto model on a complete video."""

import argparse
from copy import deepcopy
from pathlib import Path

import imageio
import torch
from torchvision.io import read_video

from dynaproto import configuration, models
from dynaproto.data import transforms
from dynaproto.visualizations import mix_inputs_with_masks


def load_model_from_checkpoint(checkpoint_path: str, config_path: str):
    """Build the saved architecture and load every checkpoint tensor strictly."""
    config = configuration.load_config(config_path)
    model_config = deepcopy(config.model)
    model_config.load_weights = None
    model_config.encoder.backbone.pretrained = False
    model_config.encoder.backbone.checkpoint_path = None
    model = models.build(model_config, config.optimizer)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, config


def prepare_video(video_path: str, transform_config):
    """Apply the validation transform to every frame and preserve its crop for display."""
    raw_video, _, metadata = read_video(video_path, pts_unit="sec")
    if raw_video.ndim != 4 or raw_video.shape[0] == 0 or raw_video.shape[-1] != 3:
        raise ValueError(f"Expected a nonempty RGB video, got shape {tuple(raw_video.shape)}.")
    video = transforms.build(transform_config)["video"](raw_video.numpy())
    if transform_config.get("use_movi_normalization", False):
        mean, std = transforms.MOVI_DEFAULT_MEAN, transforms.MOVI_DEFAULT_STD
    else:
        mean, std = transforms.IMAGENET_DEFAULT_MEAN, transforms.IMAGENET_DEFAULT_STD
    visualization = transforms.Denormalize("video", mean=mean, std=std)(video).clamp(0, 1)
    return {
        "video": video.unsqueeze(0),
        "video_visualization": visualization.permute(1, 0, 2, 3).unsqueeze(0),
        "video_fps": float(metadata.get("video_fps") or 10.0),
    }


def main(args):
    model, config = load_model_from_checkpoint(args.checkpoint, args.config)
    if config.model.input_type != "video":
        raise ValueError("Video inference requires model.input_type=video.")
    device = torch.device(args.device)
    model.to(device)
    inputs = prepare_video(args.input, config.dataset.val_pipeline.transforms)
    model_inputs = {"video": inputs["video"].to(device)}
    with torch.no_grad():
        outputs = model(model_inputs)
    frames = mix_inputs_with_masks(inputs, outputs)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_path), fps=inputs["video_fps"], macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)
    print(f"Saved {len(frames)} frames to {output_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Training configuration or saved settings.yaml"
    )
    parser.add_argument("--checkpoint", required=True, help="Trained Lightning checkpoint")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Output video path")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cpu or cuda[:index]",
    )
    main(parser.parse_args())
