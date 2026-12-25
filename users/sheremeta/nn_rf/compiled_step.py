import hashlib
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from functorch.compile import aot_function
from torch.overrides import TorchFunctionMode, resolve_name
from torch.utils._pytree import tree_flatten, tree_leaves, tree_unflatten
from torch.utils.weak import WeakTensorKeyDictionary

import returnn.frontend as rf
from returnn.log import log

# noinspection PyProtectedMember
from returnn.torch.util.graph_capture import (
    _apply_inductor_workarounds,
    inductor_disk_cache_ctx,
    inductor_fw_compiler,
)

# the compiled versions of the parts of all loops of the process, by what tells them apart (see _version)
_COMPILED: Dict[str, Callable[..., Any]] = {}

# a torch call of a part, its name and its arguments with a number for every tensor
_Call = Tuple[str, str]

# the conversions that the tensors of a trace make through torch.Tensor.to, with their type
_CONVERSIONS: Dict[Any, torch.dtype] = {
    torch.Tensor.char: torch.int8,
    torch.Tensor.byte: torch.uint8,
    torch.Tensor.int: torch.int32,
    torch.Tensor.long: torch.int64,
    torch.Tensor.half: torch.float16,
    torch.Tensor.bfloat16: torch.bfloat16,
    torch.Tensor.float: torch.float32,
    torch.Tensor.double: torch.float64,
    torch.Tensor.bool: torch.bool,
}


class _Calls(TorchFunctionMode):
    """
    Writes down the torch calls of a part and finds the tensors the part takes from outside, its inputs. In a trace every
    input is replaced by its stand-in.
    """

    def __init__(self, inputs: Sequence[torch.Tensor] = (), stand_ins: Sequence[torch.Tensor] = ()):
        """
        :param inputs: the inputs an earlier run of the part found, none in the first run
        :param stand_ins: what the trace has in place of each of them
        """
        super().__init__()
        self.inputs: List[torch.Tensor] = list(inputs)
        self.calls: List[_Call] = []
        self._stand_ins = list(stand_ins)
        # the number of an input, and a negative one for a tensor the part made
        self._numbers = WeakTensorKeyDictionary()
        self._num_made = 0
        for tensors in (inputs, stand_ins):
            for number, tensor in enumerate(tensors):
                self._numbers[tensor] = number

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
        kwargs = kwargs or {}
        if func in _CONVERSIONS:
            # one call for both, the run and the trace
            func, kwargs = torch.Tensor.to, {**kwargs, "dtype": _CONVERSIONS[func]}

        name = resolve_name(func) or str(func)
        leaves, spec = tree_flatten((args, kwargs))
        run_args, run_kwargs = tree_unflatten([self._replaced(leaf) for leaf in leaves], spec)
        result = func(*run_args, **run_kwargs)

        made = [leaf for leaf in tree_leaves(result) if isinstance(leaf, torch.Tensor)]
        if not made and not name.endswith("__setitem__"):
            # a size or a type, which only some of the tensors of a trace give through a torch call
            return result

        self.calls.append((name, f"{[self._described(leaf, name) for leaf in leaves]} {spec}"))
        for tensor in made:
            if tensor not in self._numbers:
                self._num_made += 1
                self._numbers[tensor] = -self._num_made

        return result

    def _replaced(self, leaf: Any) -> Any:
        """
        :param leaf: an argument of a call
        :return: its stand-in in a trace, for everything but an input the argument itself
        """
        if not self._stand_ins or not isinstance(leaf, torch.Tensor) or leaf not in self._numbers:
            return leaf

        number: int = self._numbers[leaf]
        return self._stand_ins[number] if number >= 0 else leaf

    def _described(self, leaf: Any, name: str) -> str:
        """
        :param leaf: an argument of a call
        :param name: the call
        :return: the number of a tensor, which is a new input where no call before made it, else the value
        """
        if not isinstance(leaf, torch.Tensor):
            return repr(leaf)

        if leaf not in self._numbers:
            assert not self._stand_ins, f"{name} takes a tensor {tuple(leaf.shape)} that the run before did not take"
            self._numbers[leaf] = len(self.inputs)
            self.inputs.append(leaf)

        return f"tensor {self._numbers[leaf]}"


def _version(calls: _Calls) -> str:
    """
    :param calls: a run of a part
    :return: what a compiled part holds as constants: its calls with their numbers, the sizes, types and layout of its
        inputs, which of them share their memory, and the autocast
    """
    storages = [tensor.untyped_storage().data_ptr() for tensor in calls.inputs]
    layout = [
        (tuple(tensor.shape), tensor.stride(), tensor.storage_offset(), tensor.dtype, storages.index(storage))
        for tensor, storage in zip(calls.inputs, storages)
    ]
    device_type = calls.inputs[0].device.type
    autocast = torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)

    return hashlib.sha256(repr((calls.calls, layout, autocast)).encode()).hexdigest()


def _run_plain(part: Callable[[], None], device_type: str) -> None:
    """
    :param part: a part
    :param device_type: the device whose autocast the part keeps, without the cache of its casts
    """
    amp, dtype = torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)
    with rf.set_static_traceable_ctx(), torch.autocast(device_type, dtype=dtype, enabled=amp, cache_enabled=False):
        part()


def _compile_and_run(part: Callable[[], None], found: _Calls) -> Callable[..., Any]:
    """
    Traces a part ahead of time, compiles it and runs it once.

    :param part: the part
    :param found: its last run
    :return: the compiled part, a function of the inputs that writes into them
    """
    _apply_inductor_workarounds()
    # emptied below, the compiled part must not keep the loop it was traced from
    traced: List[Any] = [part, found]

    def _step(*stand_ins: torch.Tensor) -> Tuple[()]:
        step, run = traced
        calls = _Calls(run.inputs, stand_ins)
        with calls:
            _run_plain(step, run.inputs[0].device.type)
        for call, wanted in zip(calls.calls, run.calls):
            assert call == wanted, f"the trace calls {call} in place of {wanted}"
        assert len(calls.calls) == len(run.calls), "the trace has other calls than the run before"

        return ()

    compiled = aot_function(
        _step,
        fw_compiler=inductor_fw_compiler(),
        keep_inference_input_mutations=True,
        num_params_buffers=len(found.inputs),
    )
    with inductor_disk_cache_ctx():
        compiled(*found.inputs)
    traced.clear()

    return compiled


class CompiledParts:
    """
    Runs the parts of a loop on state that keeps its storage, which every part writes back through :func:`assign`
    (``graph_step``). The first two calls of a part run it as it is, the second one also finds the tensors it reads and
    writes. From the third call on it runs as compiled by Inductor. A compiled part gets all its tensors as inputs, so it
    serves every later loop of the process that takes the same steps on the same sizes.
    """

    def __init__(self, *, device: str):
        """
        :param device: where the state of the loop is
        """
        self._device_type = torch.device(device).type
        # per part the run that found its inputs, None after the first call
        self._found: Dict[Callable[[], None], Optional[_Calls]] = {}
        # per part its compiled version and the inputs
        self._runs: Dict[Callable[[], None], Tuple[Callable[..., Any], List[torch.Tensor]]] = {}

    def run(self, part: Callable[[], None]) -> None:
        """
        :param part: computes values from the state and writes them into its storage, the same method in every call
        """
        if part in self._runs:
            compiled, inputs = self._runs[part]
            compiled(*inputs)
            return

        if part not in self._found:
            # makes what a part makes once and keeps, such as a length on the device
            _run_plain(part, self._device_type)
            self._found[part] = None
            return

        found = self._found[part]
        if found is None:
            found = _Calls()
            with found:
                _run_plain(part, self._device_type)
            devices = {str(tensor.device) for tensor in found.inputs}
            assert len(devices) == 1, f"{part.__qualname__} takes tensors from {sorted(devices)}"
            self._found[part] = found
            return

        version = _version(found)
        compiled = _COMPILED.get(version)
        if compiled is None:
            start = time.perf_counter()
            compiled = _COMPILED[version] = _compile_and_run(part, found)
            seconds = time.perf_counter() - start
            print(f"compiled version {len(_COMPILED)} of {part.__qualname__} in {seconds:.1f} s", file=log.v3)
        else:
            compiled(*found.inputs)
        self._runs[part] = compiled, found.inputs

    def forget(self) -> None:
        """Drops the inputs of the parts, for state that got other storage. The compiled versions stay."""
        self._found.clear()
        self._runs.clear()
