import argparse
import json
import logging
import os
import pathlib
import random
import warnings
from copy import deepcopy
from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.utilities import rank_zero_info as log_info

from dynaproto import configuration, data, metrics, models, utils

TENSORBOARD_SUBDIR = "tb"
METRICS_SUBDIR = "metrics"

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument("-v", "--verbose", action="store_true", help="Be verbose")
group.add_argument("-q", "--quiet", action="store_true", help="Suppress outputs")
parser.add_argument("-n", "--dry", action="store_true", help="Dry run (no logfiles)")
parser.add_argument(
    "--no-interactive", action="store_true", help="If running in non-interactive environment"
)
parser.add_argument("--data-dir", help="Path to data directory")
parser.add_argument("--config", help="Configuration to run")
parser.add_argument("--log-dir", required=True, help="Path to experiment log directory")
parser.add_argument("--checkpoint", help="Checkpoint to evaluate")
parser.add_argument("--output-dir", help="Directory for evaluation results")
parser.add_argument(
    "--config-file", default="settings.yaml", help="Path to experiment log directory"
)
parser.add_argument("config_overrides", nargs="*", help="Additional arguments")


def _setup_trainer_config(trainer_config: Dict[str, Any], num_samples: int) -> Dict[str, Any]:
    """Evaluate a fixed sample budget in a fresh single-process trainer."""
    trainer_config = dict(trainer_config)
    trainer_config.setdefault("accelerator", "auto")
    trainer_config.update(devices=1, num_nodes=1, strategy="auto", limit_val_batches=num_samples)
    trainer_config.pop("find_unused_parameters", None)
    return trainer_config


def _prepare_evaluation(config):
    """Use one video per batch and one ordered worker for an exact sample budget."""
    num_samples = config.final_eval_samples
    if num_samples is None:
        num_samples = config.dataset.get("val_size")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError("final_eval_samples must be a positive integer.")
    if config.dataset.val_pipeline.get("use_chunks", True):
        raise ValueError("Final evaluation requires dataset.val_pipeline.use_chunks=false.")
    config.dataset.val_batch_size = 1
    config.dataset.num_val_workers = 1
    config.trainer = _setup_trainer_config(config.setdefault("trainer", {}), num_samples)
    return num_samples


def _load_evaluation_config(args, config_overrides):
    config_file = pathlib.Path(args.log_dir, args.config_file)
    if config_file.is_file():
        config = configuration.load_config(config_file)
        if config.final_eval_samples is None and args.config:
            fallback = configuration.load_config(args.config)
            config.final_eval_samples = fallback.final_eval_samples
        return configuration.override_config(config, additional_overrides=config_overrides)
    if not args.config:
        raise ValueError(f"No saved config at {config_file}; provide --config as a fallback.")
    return configuration.load_config(args.config, config_overrides)


def _checkpoint_path(args, config):
    if args.checkpoint:
        checkpoint = pathlib.Path(args.checkpoint)
    elif config.model.load_weights:
        checkpoint = pathlib.Path(config.model.load_weights)
    else:
        final_checkpoint = pathlib.Path(args.log_dir, "checkpoints", "final.ckpt")
        checkpoint = (
            final_checkpoint
            if final_checkpoint.is_file()
            else utils.find_last_checkpoint(pathlib.Path(args.log_dir))
        )
    if checkpoint is None or not checkpoint.is_file():
        raise ValueError(f"Checkpoint file does not exist: {checkpoint}")
    return checkpoint


def _setup_loggers(args, log_path: pathlib.Path) -> Dict[str, pl.loggers.logger.Logger]:
    if args.dry:
        return {}

    # Tensorboard logs go to <log_dir>/<tensorboard_subdir>/
    logger_tensorboard = pl.loggers.TensorBoardLogger(
        save_dir=log_path, name=TENSORBOARD_SUBDIR, version=""
    )
    # CSV logs go to <log_dir>/<metrics_subdir>/version_N/metrics.csv, where N is the number of
    # restarts of the job
    logger_csv = pl.loggers.CSVLogger(save_dir=log_path, name=METRICS_SUBDIR)

    return {"tensorboard": logger_tensorboard, "csv": logger_csv}


def main(args, config_overrides=None):
    if config_overrides is None:
        config_overrides = args.config_overrides
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 or (
        torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
    ):
        raise RuntimeError("Run final evaluation in an independent single-process job.")
    config = _load_evaluation_config(args, config_overrides)
    num_samples = _prepare_evaluation(config)
    weights_path = _checkpoint_path(args, config)

    if not args.verbose or args.quiet:
        logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
        from pytorch_lightning.utilities.warnings import PossibleUserWarning

        warnings.filterwarnings("ignore", category=PossibleUserWarning)
    if args.quiet:
        warnings.filterwarnings("ignore", category=UserWarning)

    # Setup log path
    log_path: Optional[pathlib.Path] = None
    if not args.dry:
        log_path = pathlib.Path(args.output_dir or pathlib.Path(args.log_dir, "eval"))
        log_path.mkdir(parents=True, exist_ok=True)

        log_info(f"Using {log_path} as evaluation output directory")

    # Setup random seed
    if "PL_GLOBAL_SEED" in os.environ:
        # Retrieve random seed from the main process in the DDP setting
        seed = int(os.environ["PL_GLOBAL_SEED"])
    elif config.seed is not None:
        seed = config.seed
    else:
        seed = random.randint(0, 2**32 - 1)
    log_info(f"Using random seed {seed}.")
    config.seed = pl.seed_everything(seed, workers=True)

    dataset = data.build(config.dataset, data_dir=args.data_dir)
    if args.verbose:
        log_info(str(dataset))

    train_metrics = None

    if config.val_metrics is not None:
        val_metrics = {
            name: metrics.build(metric_cfg) for name, metric_cfg in config.val_metrics.items()
        }
    else:
        raise ValueError("Eval metric should be validation metrics")

    model_config = deepcopy(config.model)
    model_config.load_weights = None
    if model_config.modules_to_load is None:
        model_config.encoder.backbone.pretrained = False
        model_config.encoder.backbone.checkpoint_path = None
    model = models.build(model_config, config.optimizer, train_metrics, val_metrics)
    model.load_weights_from_checkpoint(weights_path, module_mapping=config.model.modules_to_load)
    loggers = _setup_loggers(args, log_path)
    trainer_config = config.trainer

    if log_path:
        configuration.save_config(log_path / "settings.yaml", config)

    log_info(f"Configuration:\n{OmegaConf.to_yaml(config, resolve=True)}")

    sample_check = utils.CheckValidationCallback(num_samples)
    callbacks = [sample_check]
    if not args.quiet and not args.no_interactive:
        callbacks.append(utils.PeriodicTextLoggingCallback(1))

    trainer = pl.Trainer(
        max_epochs=-1,  # We control training duration using `max_steps`
        check_val_every_n_epoch=None,  # We do not use epochs for training
        default_root_dir=log_path,
        callbacks=callbacks,
        logger=[logger for logger in loggers.values()] if loggers else False,
        enable_progress_bar=(not args.quiet and not args.no_interactive),
        enable_model_summary=not args.quiet,
        enable_checkpointing=False,
        **trainer_config,
    )
    results = trainer.validate(model=model, datamodule=dataset)
    if log_path:
        result = {
            "checkpoint": str(weights_path.resolve()),
            "num_samples": len(sample_check.keys),
            "metrics": results[0] if results else {},
        }
        (log_path / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return results


if __name__ == "__main__":
    main(parser.parse_args())
