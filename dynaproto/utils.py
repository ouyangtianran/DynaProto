import datetime
import functools
import itertools
import os
import pathlib
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import pytorch_lightning as pl
import torch
import torchmetrics


def make_build_fn(pymodule_name: str, group_name: str):
    """Decorator for build functions.

    Automatically calls classes/functions in the decorated build function's module.
    """

    def decorator(wrapped_fn: Callable):
        @functools.wraps(wrapped_fn)
        def build_fn(
            config, name: Optional[str] = None, default_name: Optional[str] = None, **kwargs
        ):
            if config is None:
                raise ValueError(f"No config specified while building {group_name}")
            name = name or config.get("name") or default_name
            if name is None:
                raise ValueError(f"No name specified while building {group_name}")

            # Build modules with special handling
            module = wrapped_fn(config, name, **kwargs)

            # Build modules which do not need special handling
            if module is None:
                cls = get_class_by_name(pymodule_name, name)
                if cls is not None:
                    module = cls(**config_as_kwargs(config), **kwargs)
                else:
                    raise ValueError(f"Unknown {group_name} `{name}`")

            return module

        return build_fn

    return decorator


def get_class_by_name(module_name: str, name: str):
    pymodule = sys.modules[module_name]
    if name in pymodule.__dict__:
        return pymodule.__dict__[name]
    else:
        return None


def make_log_dir(
    log_dir: str,
    name: Optional[str] = None,
    group: Optional[str] = None,
    subdir: Optional[str] = None,
) -> pathlib.Path:
    time = datetime.datetime.now()
    timestamp = f"{time:%Y-%m-%d-%H-%M-%S}"
    dir_name = f"{name}_{timestamp}" if name is not None else timestamp

    log_path = pathlib.Path(log_dir)
    if group:
        log_path = log_path / group
    if subdir:
        log_path = log_path / subdir
    log_path = log_path / dir_name

    count = 2
    while log_path.is_dir():
        log_path = log_path.with_name(f"{dir_name}_{count}")
        count += 1

    log_path.mkdir(parents=True, exist_ok=True)
    return log_path


def config_as_kwargs(
    config, to_filter: Optional[Iterable[str]] = None, defaults: Dict[str, Any] = None
) -> Dict[str, Any]:
    """Build kwargs for constructor from config dictionary."""
    always_filter = ("name",)
    if to_filter:
        to_filter = tuple(itertools.chain(always_filter, to_filter))
    else:
        to_filter = always_filter
    if defaults:
        # Defaults come first such that they can be overwritten by config
        to_iter = itertools.chain(defaults.items(), config.items())
    else:
        to_iter = config.items()
    return {k: v for k, v in to_iter if k not in to_filter}


def write_path(root: Any, path: str, value: Any):
    elems = path.split(".")
    parent = read_path(root, path, elems[:-1])
    elem = elems[-1]
    if isinstance(parent, Mapping):
        parent[elem] = value
    elif isinstance(parent, Sequence):
        try:
            index = int(elem)
        except ValueError:
            raise ValueError(
                f"Element {elem} of path `{path}` can not be converted into index "
                f"to index into sequence."
            ) from None
        parent[index] = value
    else:
        raise ValueError(
            f"Can not handle datatype {type(parent)} at element {elem} of path `{path}`"
        )


def read_path(
    root: Any, path: Optional[str] = None, elements: Optional[List[str]] = None, error: bool = True
):
    if path is not None and elements is None:
        elements = path.split(".")
    elif path is None and elements is None:
        raise ValueError("`elements` and `path` can not both be `None`")

    current = root
    for elem in elements:
        if isinstance(current, Mapping):
            next = current.get(elem)
            if next is None:
                if not error:
                    return None
                if path is None:
                    path = ".".join(elements)
                raise ValueError(
                    f"Can not use element {elem} of path `{path}` to access into "
                    f"dictionary. Available options are {', '.join(list(current))}"
                )
        elif isinstance(current, Sequence):
            try:
                index = int(elem)
            except ValueError:
                if not error:
                    return None
                if path is None:
                    path = ".".join(elements)
                raise ValueError(
                    f"Element {elem} of path `{path}` can not be converted to index into sequence."
                ) from None

            try:
                next = current[index]
            except IndexError:
                if not error:
                    return None
                if path is None:
                    path = ".".join(elements)
                raise ValueError(
                    f"Can not use element {elem} of path `{path}` to access into "
                    f"sequence of length {len(current)}"
                ) from None
        elif hasattr(current, elem):
            next = getattr(current, elem)
        else:
            if not error:
                return None
            if path is None:
                path = ".".join(elements)
            raise ValueError(
                f"Can not handle datatype {type(current)} at element " f"{elem} of path `{path}`"
            )

        current = next

    return current


def to_dict_recursive(dict_) -> dict:
    dict_ = {**dict_}
    for key, value in dict_.items():
        if isinstance(value, dict):
            dict_[key] = to_dict_recursive(value)
    return dict_


def get_rank() -> int:
    """Get rank of process.

    From pytorch lightning.
    """
    # SLURM_PROCID can be set even if SLURM is not managing the multiprocessing,
    # therefore LOCAL_RANK needs to be checked first
    rank_keys = ("RANK", "LOCAL_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")
    for key in rank_keys:
        rank = os.environ.get(key)
        if rank is not None:
            return int(rank)
    return 0


class PeriodicTextLoggingCallback(pl.callbacks.Callback):
    """Emit compact plain-text training and validation summaries."""

    def __init__(self, every_n_steps: int):
        super().__init__()
        self.every_n_steps = max(int(every_n_steps), 1)
        self.start_time: Optional[float] = None
        self.last_logged_step = -1
        self.last_validation_step = -1

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            return float(value.detach().cpu().item())
        if isinstance(value, (int, float)):
            return float(value)
        return None

    def _elapsed_minutes(self) -> Optional[float]:
        if self.start_time is None:
            return None
        return (time.time() - self.start_time) / 60.0

    @staticmethod
    def _ordered_metric_items(values: Mapping[str, float], preferred_order: Sequence[str]):
        items = []
        for key in preferred_order:
            if key in values:
                items.append(f"{key}={values[key]:.4f}")

        extras = sorted(key for key in values if key not in preferred_order)
        items.extend(f"{key}={values[key]:.4f}" for key in extras)
        return items

    def _split_metrics(self, metrics: Mapping[str, Any], prefix: str):
        loss_values = {}
        decoder_values = {}
        grouping_values = {}

        for key in sorted(metrics):
            if not key.startswith(prefix):
                continue
            value = self._to_float(metrics[key])
            if value is None:
                continue

            display_key = key[len(prefix) :]
            if display_key.endswith("_grouping"):
                display_key = display_key[: -len("_grouping")]

            if "grouping" in key:
                grouping_values[display_key] = value
            elif "loss" in key:
                loss_values[display_key] = value
            else:
                decoder_values[display_key] = value

        losses = self._ordered_metric_items(
            loss_values,
            (
                "loss",
                "loss_featrec",
                "loss_ss",
            ),
        )
        decoder = self._ordered_metric_items(
            decoder_values,
            (
                "ari",
                "image_ari",
                "mbo",
                "image_mbo",
                "gate_mean",
                "slot_quality_mean",
            ),
        )
        grouping = self._ordered_metric_items(
            grouping_values, ("ari", "image_ari", "mbo", "image_mbo")
        )
        return losses, decoder, grouping

    @staticmethod
    def _has_metrics_with_prefix(metrics: Mapping[str, Any], prefix: str) -> bool:
        return any(key.startswith(prefix) for key in metrics)

    def _emit_grouped_metrics(
        self,
        *,
        step: int,
        prefix: str,
        metrics: Mapping[str, Any],
        lr: Optional[float] = None,
        label: Optional[str] = None,
    ):
        losses, decoder, grouping = self._split_metrics(metrics, prefix)
        if not losses and not decoder and not grouping:
            return

        elapsed = self._elapsed_minutes()
        mode = label if label is not None else (prefix[:-1] if prefix.endswith("/") else prefix)

        first_line = [mode, f"step={step}"]
        if elapsed is not None:
            first_line.append(f"elapsed={elapsed:.1f}m")
        if lr is not None:
            first_line.append(f"lr={float(lr):.6g}")
        if losses:
            first_line.extend(losses)

        if first_line:
            print(" | ".join(first_line), flush=True)
        if decoder:
            print("decoder | " + " | ".join(decoder), flush=True)
        if grouping:
            print("grouping | " + " | ".join(grouping), flush=True)

    def on_train_start(self, trainer, pl_module):
        self.start_time = time.time()
        self.last_logged_step = -1
        self.last_validation_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return

        step = trainer.global_step
        if step <= 0 or step == self.last_logged_step or step % self.every_n_steps != 0:
            return

        lr = None
        if trainer.optimizers:
            lr = trainer.optimizers[0].param_groups[0].get("lr")

        self._emit_grouped_metrics(
            step=step,
            prefix="train/",
            metrics=trainer.logged_metrics,
            lr=lr,
        )
        self.last_logged_step = step

    def on_validation_end(self, trainer, pl_module):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return

        step = trainer.global_step
        if step == self.last_validation_step:
            return

        callback_metrics = trainer.callback_metrics
        if not self._has_metrics_with_prefix(callback_metrics, "val/"):
            return

        print("", flush=True)
        self._emit_grouped_metrics(
            step=step,
            prefix="val/",
            metrics=callback_metrics,
            label="val",
        )
        self.last_validation_step = step


class CheckValidationCallback(pl.callbacks.Callback):
    """Callback that checks that each sample of the validation set is sampled exactly once.

    This is useful because the distributed logic makes it difficult to guarantee that each sample
    is seen exactly once across a validation epoch.
    """

    def __init__(self, num_expected_val_samples: Optional[int]):
        super().__init__()
        self.num_expected_val_samples = num_expected_val_samples
        self.keys: List[str] = []
        self.num_unique_keys = torchmetrics.SumMetric()

    def on_validation_start(self, trainer, pl_module):
        self.keys = []
        self.num_unique_keys.to(pl_module.device)
        self.num_unique_keys.reset()

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx):
        self.keys.extend([key for key in batch["__key__"] if key != "PADDING"])

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return  # During Lightning's sanity check, there are fewer batches

        num_keys = len(self.keys)
        num_unique_keys = len(set(self.keys))
        if num_keys != num_unique_keys:
            # We only check whether the keys are unique per node, and rely on that sharding correctly
            # splits the samples across nodes.
            raise ValueError(
                f"Detected repeated validation sample: gathered {num_keys} keys, but "
                "only {num_unique_keys} unique keys."
            )

        self.num_unique_keys.update(
            torch.tensor(num_unique_keys, dtype=torch.int64, device=pl_module.device)
        )
        num_unique_keys_sum = int(self.num_unique_keys.compute().cpu().item())
        if (
            self.num_expected_val_samples is not None
            and self.num_expected_val_samples != num_unique_keys_sum
        ):
            raise ValueError(
                f"Expected to see {self.num_expected_val_samples} keys, but "
                f"gathered {num_unique_keys_sum} keys"
            )


def find_last_checkpoint(log_path: pathlib.Path) -> pathlib.Path:
    checkpoints = log_path.glob("**/*.ckpt")
    return max(checkpoints, default=None, key=os.path.getctime)
