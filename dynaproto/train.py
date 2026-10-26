import argparse
import json
import logging
import os
import pathlib
import random
import sys
import warnings
from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.utilities import rank_zero_info as log_info

from dynaproto import configuration, data, metrics, models, utils

RESULT_FINISHED = 0
RESULT_TIMEOUT = 1
RESULT_INCOMPLETE = 2

CHECKPOINT_SUBDIR = "checkpoints"
TENSORBOARD_SUBDIR = "tb"
METRICS_SUBDIR = "metrics"
COMPLETION_FILE = "training_complete.json"
FINAL_CONFIG_FILE = "final_settings.yaml"
FINAL_CHECKPOINT_FILE = "final.ckpt"


parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument("-v", "--verbose", action="store_true", help="Be verbose")
group.add_argument("-q", "--quiet", action="store_true", help="Suppress outputs")
parser.add_argument("-n", "--dry", action="store_true", help="Dry run (no logfiles)")
parser.add_argument(
    "--no-interactive", action="store_true", help="If running in non-interactive environment"
)
parser.add_argument("--no-tensorboard", action="store_true", help="Do not write tensorboard logs")
parser.add_argument(
    "--check-validation", action="store_true", help="Run correctness checks on data used during eval"
)
parser.add_argument(
    "--use-optimizations", action="store_true", help="Enable Pytorch performance optimizations"
)
parser.add_argument("--timeout", help="Stop training after this time (format: DD:HH:MM:SS)")
parser.add_argument("--data-dir", help="Path to data directory")
parser.add_argument("--log-dir", default="./logs", help="Path to log directory")
parser.add_argument(
    "--no-sub-logdirs", action="store_true", help="Directly use log dir to store logs"
)
parser.add_argument(
    "--continue",
    dest="continue_from",
    type=pathlib.Path,
    help="Continue training from this log folder or checkpoint path",
)
parser.add_argument("--config_overrides_file", help="Configuration to override")
parser.add_argument(
    "--local-rank",
    "--local_rank",
    dest="local_rank",
    type=int,
    default=0,
    help=argparse.SUPPRESS,
)
parser.add_argument("config", help="Configuration to run")
parser.add_argument("config_overrides", nargs="*", help="Additional arguments")


def _validation_batch_limit(num_samples: int, world_size: int, batch_size: int) -> int:
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError("train_val_samples must be a positive integer or null.")
    global_batch_size = world_size * batch_size
    if global_batch_size <= 0 or num_samples % global_batch_size:
        raise ValueError(
            f"train_val_samples={num_samples} must be divisible by world_size * "
            f"val_batch_size={global_batch_size} to select an exact number of samples."
        )
    return num_samples // global_batch_size


class TrainingControlCallback(pl.Callback):
    """Apply the global validation budget after distributed setup."""

    def __init__(self, num_samples: Optional[int], log_path: Optional[pathlib.Path]):
        self.num_samples = num_samples
        self.log_path = log_path

    def on_fit_start(self, trainer, pl_module):
        if self.log_path is not None:
            if trainer.is_global_zero:
                (self.log_path / COMPLETION_FILE).unlink(missing_ok=True)
            trainer.strategy.barrier()
        if self.num_samples is None:
            return
        dataset = trainer.datamodule
        batch_size = getattr(dataset, "val_batch_size", None)
        if batch_size is None:
            batch_size = getattr(dataset, "batch_size", None)
        if batch_size is None:
            raise ValueError("The data module must expose val_batch_size or batch_size.")
        val_size = getattr(dataset, "val_size", None)
        if val_size is not None and self.num_samples > val_size:
            raise ValueError(
                f"train_val_samples={self.num_samples} exceeds dataset.val_size={val_size}."
            )
        trainer.limit_val_batches = _validation_batch_limit(
            self.num_samples, trainer.world_size, batch_size
        )
        log_info(
            f"Training validation uses {self.num_samples} samples globally "
            f"({trainer.limit_val_batches} batches per rank)."
        )


def _finalize_training(trainer, config, log_path, timer=None):
    """Publish the final checkpoint only after the requested training steps finish."""
    if timer is not None and timer.time_remaining() <= 0:
        return RESULT_TIMEOUT
    if (
        trainer.interrupted
        or trainer.max_steps < 0
        or trainer.global_step < trainer.max_steps
        or trainer.fast_dev_run
    ):
        return RESULT_INCOMPLETE
    if log_path is None:
        return RESULT_FINISHED

    log_path = pathlib.Path(log_path).resolve()
    checkpoint = log_path / CHECKPOINT_SUBDIR / FINAL_CHECKPOINT_FILE
    if trainer.is_global_zero:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    trainer.strategy.barrier()
    trainer.save_checkpoint(str(checkpoint))
    trainer.strategy.barrier()
    if trainer.is_global_zero:
        config_path = log_path / FINAL_CONFIG_FILE
        configuration.save_config(config_path, config)
        completion = {
            "checkpoint": str(checkpoint),
            "config": str(config_path),
            "global_step": int(trainer.global_step),
            "max_steps": int(trainer.max_steps),
        }
        pending = log_path / f"{COMPLETION_FILE}.tmp"
        pending.write_text(json.dumps(completion, indent=2) + "\n")
        pending.replace(log_path / COMPLETION_FILE)
    trainer.strategy.barrier()
    return RESULT_FINISHED


def _setup_callbacks(args, config, log_path: pathlib.Path, dataset=None) -> Dict[str, pl.Callback]:
    if config.train_val_samples is not None and "limit_val_batches" in config.trainer:
        raise ValueError(
            "Use train_val_samples instead of trainer.limit_val_batches during training."
        )
    callbacks = {"training_control": TrainingControlCallback(config.train_val_samples, log_path)}

    if not args.dry:
        # Explicitly construct model checkpoint to have control over checkpoints directory
        checkpointer = pl.callbacks.ModelCheckpoint(
            log_path / CHECKPOINT_SUBDIR,
            filename="{step}",
            every_n_train_steps=config.checkpoint_every_n_steps,
            save_top_k=2,
            monitor="step",
            mode="max",
            verbose=args.verbose,
        )
        callbacks["checkpointer"] = checkpointer

        # Monitor learning rates
        lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval="step")
        callbacks["lr_monitor"] = lr_monitor

        if not args.quiet and not sys.stdout.isatty():
            callbacks["text_logger"] = utils.PeriodicTextLoggingCallback(500)

    if args.check_validation:
        assert dataset is not None
        val_size = config.train_val_samples
        if val_size is None:
            val_size = getattr(dataset, "val_size", None)
        callbacks["check_validation"] = utils.CheckValidationCallback(val_size)

    if args.timeout:
        timer = pl.callbacks.Timer(duration=args.timeout, interval="step", verbose=args.verbose)
        callbacks["timer"] = timer

    return callbacks


def _setup_loggers(args, log_path: pathlib.Path) -> Dict[str, pl.loggers.logger.Logger]:
    if args.dry:
        return {}

    loggers = {}
    if not args.no_tensorboard:
        # Tensorboard logs go to <log_dir>/<tensorboard_subdir>/
        loggers["tensorboard"] = pl.loggers.TensorBoardLogger(
            save_dir=log_path, name=TENSORBOARD_SUBDIR, version=""
        )

    # CSV logs go to <log_dir>/<metrics_subdir>/version_N/metrics.csv, where N is the number of
    # restarts of the job
    loggers["csv"] = pl.loggers.CSVLogger(save_dir=log_path, name=METRICS_SUBDIR)

    return loggers


def _get_requested_num_devices(trainer_config: Dict[str, Any]) -> Optional[int]:
    devices = trainer_config.get("devices")
    if devices is None or devices == "auto":
        return None
    if isinstance(devices, int):
        return devices
    if isinstance(devices, str) and devices.isdigit():
        return int(devices)
    if isinstance(devices, (list, tuple)):
        return len(devices)
    return None


def _setup_trainer_config(trainer_config: Dict[str, Any]) -> Dict[str, Any]:
    # Configure number of training steps
    if "max_steps" not in trainer_config:
        trainer_config["max_steps"] = 100000
        log_info(f"Setting number of training steps to {trainer_config['max_steps']}")

    if "max_epochs" in trainer_config:
        del trainer_config["max_epochs"]
        log_info("Removing `max_epochs` from config because we do not use it")

    # Configure validation frequency
    if "val_check_interval" not in trainer_config:
        trainer_config["val_check_interval"] = 5000
        log_info(f"Setting `val_check_interval` to {trainer_config['val_check_interval']}")

    if "check_val_every_n_epoch" in trainer_config:
        del trainer_config["check_val_every_n_epoch"]
        log_info("Removing `check_val_every_n_epoch` from config because we do not use it")

    # Configure logging frequency
    if "log_every_n_steps" not in trainer_config:
        trainer_config["log_every_n_steps"] = 100
        log_info(f"Setting logging frequency to every {trainer_config['log_every_n_steps']} steps")

    # Let Pytorch Lightning select the device if not specified otherwise.
    if "accelerator" not in trainer_config:
        trainer_config["accelerator"] = "auto"

    # Automatically select DDP as strategy if possible and not specified otherwise.
    requested_devices = _get_requested_num_devices(trainer_config)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    num_nodes = int(trainer_config.get("num_nodes", 1))
    should_use_ddp = (
        trainer_config.get("accelerator") != "cpu"
        and torch.cuda.is_available()
        and (
            world_size > 1
            or num_nodes > 1
            or (requested_devices is None and torch.cuda.device_count() > 1)
            or (requested_devices is not None and requested_devices > 1)
        )
    )
    if "strategy" not in trainer_config and should_use_ddp:
        strategy = "ddp_find_unused_parameters_false"
        if "find_unused_parameters" in trainer_config:
            if trainer_config["find_unused_parameters"]:
                strategy = "ddp"
            del trainer_config["find_unused_parameters"]
        log_info(f"Setting distributed strategy to {strategy}.")
        trainer_config["strategy"] = strategy

    return trainer_config


def main(args, config_overrides=None):
    rank_zero = utils.get_rank() == 0
    if config_overrides is None:
        config_overrides = args.config_overrides
    config = configuration.load_config(args.config, config_overrides)
    if args.config_overrides_file is not None:
        config = configuration.override_config(
            config,
            override_config_path=args.config_overrides_file,
            additional_overrides=config_overrides,
        )

    if not args.verbose or args.quiet:
        logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
        from pytorch_lightning.utilities.warnings import PossibleUserWarning

        warnings.filterwarnings("ignore", category=PossibleUserWarning)
    if args.quiet:
        warnings.filterwarnings("ignore", category=UserWarning)

    # Setup log path
    log_path: Optional[pathlib.Path] = None
    if not args.dry:
        if "DYNAPROTO_LOG_PATH" in os.environ:
            # Retrieve log path from the main process in the DDP setting
            log_path = pathlib.Path(os.environ["DYNAPROTO_LOG_PATH"])
        elif args.continue_from and args.continue_from.is_dir():
            # If `continue` points to a directory, use it as the output logging directory
            log_path = args.continue_from
        else:
            if args.no_sub_logdirs:
                log_path = pathlib.Path(args.log_dir)
                log_path.mkdir(parents=True, exist_ok=True)
            else:
                log_path = utils.make_log_dir(
                    args.log_dir,
                    config.experiment_name,
                    config.experiment_group,
                    getattr(config, "experiment_subdir", None),
                )
        log_info(f"Using {log_path} as output directory")

    # Find checkpoint for automatic resuming of training
    ckpt_path: Optional[str] = None
    if args.continue_from:
        if args.continue_from.is_file() and args.continue_from.suffix == ".ckpt":
            ckpt_path = args.continue_from
        elif args.continue_from.is_dir():
            ckpt_path = utils.find_last_checkpoint(args.continue_from)
        else:
            raise ValueError("Unclear --continue argument: should be .ckpt file or directory")
    elif not args.dry:
        ckpt_path = utils.find_last_checkpoint(log_path)
        if ckpt_path is not None:
            log_info(f"Auto-resuming training from checkpoint {ckpt_path}")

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

    if args.use_optimizations:
        torch.backends.cudnn.benchmark = True
        # Allow use of TensorFloat-32 on Ampere devices
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataset = data.build(config.dataset, data_dir=args.data_dir)
    if args.verbose:
        log_info(str(dataset))

    if config.train_metrics is not None:
        train_metrics = {
            name: metrics.build(config) for name, config in config.train_metrics.items()
        }
    else:
        train_metrics = None

    if config.val_metrics is not None:
        val_metrics = {name: metrics.build(config) for name, config in config.val_metrics.items()}
    else:
        val_metrics = None

    model = models.build(config.model, config.optimizer, train_metrics, val_metrics)

    callbacks = _setup_callbacks(args, config, log_path, dataset)
    loggers = _setup_loggers(args, log_path)
    trainer_config = _setup_trainer_config(config.setdefault("trainer", {}))

    # Save the final configuration
    if rank_zero and log_path and not (log_path / "settings.yaml").exists():
        configuration.save_config(log_path / "settings.yaml", config)

    if "tensorboard" in loggers:
        loggers["tensorboard"].log_hyperparams(config)

    log_info(f"Configuration:\n{OmegaConf.to_yaml(config, resolve=True)}")

    # When running DDP, expose log path to other processes through environment variable
    if "strategy" in trainer_config and trainer_config["strategy"].startswith("ddp"):
        os.environ["DYNAPROTO_LOG_PATH"] = str(log_path)

    log_info(f"trainer_config = {trainer_config}")
    log_info(f"torch.cuda.device_count() = {torch.cuda.device_count()}")

    trainer = pl.Trainer(
        max_epochs=-1,  # We control training duration using `max_steps`
        check_val_every_n_epoch=None,  # We do not use epochs for training
        default_root_dir=log_path,
        callbacks=[callback for callback in callbacks.values()],
        logger=[logger for logger in loggers.values()] if loggers else False,
        enable_progress_bar=(not args.quiet and not args.no_interactive and sys.stdout.isatty()),
        enable_model_summary=not args.quiet,
        enable_checkpointing="checkpointer" in callbacks,
        **trainer_config,
    )

    log_info(f"trainer.num_devices = {trainer.num_devices}")
    log_info(f"trainer.world_size = {trainer.world_size}")

    if ckpt_path is not None:
        log_info(f"Resuming training from checkpoint {ckpt_path}")
    else:
        log_info("Starting training from scratch")

    trainer.fit(model=model, datamodule=dataset, ckpt_path=ckpt_path)

    return _finalize_training(trainer, config, log_path, callbacks.get("timer"))


if __name__ == "__main__":
    sys.exit(main(parser.parse_args()))
