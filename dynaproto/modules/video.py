from typing import Any, Dict, List, Mapping, Optional

import torch
from torch import nn

from dynaproto.utils import make_build_fn


@make_build_fn(__name__, "video module")
def build(config, name: str, **kwargs):
    pass


class LatentProcessor(nn.Module):
    """Updates latent state based on inputs and state and predicts next state."""

    def __init__(
        self,
        corrector: nn.Module,
        predictor: Optional[nn.Module] = None,
        state_key: str = "slots",
        first_step_corrector_args: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.corrector = corrector
        self.predictor = predictor
        self.state_key = state_key
        if first_step_corrector_args is not None:
            self.first_step_corrector_args = first_step_corrector_args
        else:
            self.first_step_corrector_args = None

    def forward(
        self, state: torch.Tensor, inputs: Optional[torch.Tensor], time_step: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        assert state.ndim == 3
        assert inputs is None or inputs.ndim == 3
        if inputs is not None:
            if time_step == 0 and self.first_step_corrector_args:
                corrector_output = self.corrector(state, inputs, **self.first_step_corrector_args)
            else:
                corrector_output = self.corrector(state, inputs)
            updated_state = corrector_output[self.state_key]
        else:
            corrector_output = None
            updated_state = state
        if self.predictor:
            predicted_state = self.predictor(updated_state)
        else:
            predicted_state = updated_state
        out = {
            "state": updated_state,
            "state_predicted": predicted_state,
            "corrector": corrector_output,
        }
        return out


class MapOverTime(nn.Module):
    """Wrapper applying wrapped module independently to each time step.

    Assumes batch is first dimension, time is second dimension.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        batch_size = None
        seq_len = None
        flattened_args = []
        for idx, arg in enumerate(args):
            B, T = arg.shape[:2]
            if not batch_size:
                batch_size = B
            elif batch_size != B:
                raise ValueError(
                    f"Inconsistent batch size of {B} of argument {idx}, was {batch_size} before."
                )
            if not seq_len:
                seq_len = T
            elif seq_len != T:
                raise ValueError(
                    f"Inconsistent sequence length of {T} of argument {idx}, was {seq_len} before."
                )
            flattened_args.append(arg.flatten(0, 1))
        if any((isinstance(value, torch.Tensor) for value in kwargs.values())):
            raise ValueError("MapOverTime tensor inputs should be passed positionally.")
        outputs = self.module(*flattened_args, **kwargs)
        return _unflatten_time_outputs(outputs, batch_size, seq_len)


def _unflatten_time_outputs(outputs, batch_size: int, seq_len: int):
    if isinstance(outputs, Mapping):
        return {
            key: _unflatten_time_outputs(value, batch_size, seq_len)
            for key, value in outputs.items()
        }
    if isinstance(outputs, torch.Tensor):
        return outputs.unflatten(0, (batch_size, seq_len))
    return outputs


class ScanOverTime(nn.Module):
    """Wrapper applying wrapped module recurrently over time steps"""

    def __init__(
        self, module: nn.Module, next_state_key: str = "state_predicted", pass_step: bool = True
    ) -> None:
        super().__init__()
        self.module = module
        self.next_state_key = next_state_key
        self.pass_step = pass_step

    def forward(self, initial_state: torch.Tensor, inputs: torch.Tensor):
        seq_len = inputs.shape[1]
        state = initial_state
        outputs = []
        for t in range(seq_len):
            if self.pass_step:
                output = self.module(state, inputs[:, t], t)
            else:
                output = self.module(state, inputs[:, t])
            outputs.append(output)
            state = output[self.next_state_key]
        return merge_dict_trees(outputs, axis=1)


def merge_dict_trees(trees: List[Mapping], axis: int = 0):
    """Stack all leafs given a list of dictionaries trees.

    Example:
    x = merge_dict_trees([
        {
            "a": torch.ones(2, 1),
            "b": {"x": torch.ones(2, 2)}
        },
        {
            "a": torch.ones(3, 1),
            "b": {"x": torch.ones(1, 2)}
        }
    ])

    x == {
        "a": torch.ones(5, 1),
        "b": {"x": torch.ones(3, 2)}
    }
    """
    out = {}
    if len(trees) > 0:
        ref_tree = trees[0]
        for key, value in ref_tree.items():
            values = [tree[key] for tree in trees]
            if isinstance(value, torch.Tensor):
                out[key] = torch.stack(values, axis)
            elif isinstance(value, Mapping):
                out[key] = merge_dict_trees(values, axis)
            else:
                out[key] = values
    return out
