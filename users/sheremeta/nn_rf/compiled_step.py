import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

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

from i6_experiments.users.sheremeta.nn_rf.graph_step import GraphRecorder

# the name of a torch call and its arguments with a number for every tensor
_Call = Tuple[str, str]

# the conversions that a trace makes through torch.Tensor.to and the type of each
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
    Writes down the torch calls of a loop function and finds its inputs. These are the tensors that the loop function
    uses and does not make itself. In a trace every input is replaced by its stand-in.
    """

    def __init__(self, inputs: Sequence[torch.Tensor] = (), stand_ins: Sequence[torch.Tensor] = ()):
        """
        :param inputs: the inputs that an earlier run of the loop function found. The first run gets none.
        :param stand_ins: what the trace uses in place of each input
        """
        super().__init__()
        self.inputs: List[torch.Tensor] = list(inputs)
        self.calls: List[_Call] = []
        self._stand_ins = list(stand_ins)
        # the number of an input counts from 0
        # a tensor that the loop function made has a negative number
        self._numbers = WeakTensorKeyDictionary()
        self._num_made = 0
        for tensors in (inputs, stand_ins):
            for number, tensor in enumerate(tensors):
                self._numbers[tensor] = number

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
        kwargs = kwargs or {}
        if func in _CONVERSIONS:
            # give the run and the trace the same call
            func, kwargs = torch.Tensor.to, {**kwargs, "dtype": _CONVERSIONS[func]}

        name = resolve_name(func) or str(func)
        leaves, spec = tree_flatten((args, kwargs))
        run_args, run_kwargs = tree_unflatten([self._replaced(leaf) for leaf in leaves], spec)
        result = func(*run_args, **run_kwargs)

        made = [leaf for leaf in tree_leaves(result) if isinstance(leaf, torch.Tensor)]
        if not made and not name.endswith("__setitem__"):
            # skip sizes and types because only some tensors of a trace give them through a torch call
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
        :return: the stand-in of an input in a trace. Everything else stays as it is.
        """
        if not self._stand_ins or not isinstance(leaf, torch.Tensor) or leaf not in self._numbers:
            return leaf

        number: int = self._numbers[leaf]
        return self._stand_ins[number] if number >= 0 else leaf

    def _described(self, leaf: Any, name: str) -> str:
        """
        :param leaf: an argument of a call
        :param name: the call
        :return: the number of a tensor or the value of another argument. A tensor that no earlier call made is a new
            input.
        """
        if not isinstance(leaf, torch.Tensor):
            return repr(leaf)

        if leaf not in self._numbers:
            assert not self._stand_ins, f"{name} takes a tensor {tuple(leaf.shape)} that the run before did not take"
            self._numbers[leaf] = len(self.inputs)
            self.inputs.append(leaf)

        return f"tensor {self._numbers[leaf]}"


def _layout(tensors: Sequence[torch.Tensor]) -> Tuple[Any, ...]:
    """
    Collects what is constant in a compiled loop function.

    :param tensors: the tensors of a loop (see :class:`CompiledParts`)
    :return: the sizes, strides and types of the tensors, which of them share their memory and the autocast
    """
    devices = {str(tensor.device) for tensor in tensors}
    assert len(devices) == 1, f"the tensors of a loop are on one device, not on {sorted(devices)}"

    storages: Dict[int, int] = {}
    layout = tuple(
        (
            tuple(tensor.shape),
            tensor.stride(),
            tensor.storage_offset(),
            tensor.dtype,
            storages.setdefault(tensor.untyped_storage().data_ptr(), len(storages)),
        )
        for tensor in tensors
    )
    device_type = tensors[0].device.type

    return layout, torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)


def _run_plain(part: Callable[[], None], device_type: str) -> None:
    """
    Runs a loop function as it is under the current autocast without the cache of its casts.

    :param part: the loop function
    :param device_type: the device type of the autocast
    """
    amp, dtype = torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)
    with rf.set_static_traceable_ctx(), torch.autocast(device_type, dtype=dtype, enabled=amp, cache_enabled=False):
        part()


def _compile_and_run(part: Callable[[], None], found: _Calls) -> Callable[..., Any]:
    """
    Traces a loop function ahead of time, compiles it and runs it once.

    :param part: the loop function
    :param found: its last run
    :return: the compiled loop function. It takes the inputs and updates the search state among them in place.
    """
    _apply_inductor_workarounds()
    # emptied below because the compiled loop function must not keep the loop it was traced from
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


def _taken(part: Callable[[], None], found: _Calls, tensors: Sequence[torch.Tensor]) -> List[int]:
    """
    :param part: a loop function
    :param found: a run of it
    :param tensors: the tensors of its loop (see :class:`CompiledParts`)
    :return: the numbers of the tensors that the loop function takes in the order of its inputs
    """
    numbers = {id(tensor): number for number, tensor in enumerate(tensors)}
    for index, tensor in enumerate(found.inputs):
        if id(tensor) not in numbers:
            call = next(name for name, described in found.calls if f"'tensor {index}'" in described)
            raise AssertionError(
                f"{part.__qualname__} takes a tensor {tuple(tensor.shape)} of {tensor.dtype} on {tensor.device} in"
                f" {call} that is not among the tensors of its loop"
            )

    return [numbers[id(tensor)] for tensor in found.inputs]


@dataclass(frozen=True)
class _Version:
    """
    A compiled loop function.

    :param compiled: the compiled code. It takes the inputs and updates the search state among them in place.
    :param taken: the numbers of the inputs among the tensors of a loop
    """

    compiled: Callable[..., Any]
    taken: List[int]

    def bound(self, tensors: Sequence[torch.Tensor], *, name: str) -> Callable[[], None]:
        """
        :param tensors: the tensors of a loop
        :param name: the name of the loop function
        :return: a function that runs the compiled loop function on these tensors and keeps them
        """
        compiled, inputs = self.compiled, [tensors[number] for number in self.taken]

        def _run() -> None:
            compiled(*inputs)

        _run.__qualname__ = f"compiled {name}"

        return _run


# the compiled loop functions of all searches of the process
# the key is the program of the loop, the name of the loop function and the result of _layout
_COMPILED: Dict[Tuple[Hashable, str, Tuple[Any, ...]], _Version] = {}


class CompiledParts:
    """
    Compiles the loop functions of a search with Inductor, the compiler of PyTorch, and runs them. Every loop function
    updates the search state in place (see ``assign`` in ``graph_step``).

    A compiled loop function gets all its tensors as inputs. Later loops of the process with the same program and the
    same tensor sizes use it from their first call on. The first two calls of a new loop function run it as it is and
    the third call compiles it.

    The compiled loop functions run through a recorder. The host launches a loop function as a whole instead of kernel
    by kernel if the recorder records it into a CUDA graph.
    """

    def __init__(self, tensors: Callable[[], Sequence[torch.Tensor]], *, program: Hashable, recorder: GraphRecorder):
        """
        :param tensors: gives every tensor that the loop functions read or write and do not make themselves. The tensors
            are on one device and all loops of the program give them in the same order. A loop function may leave some
            of them out.
        :param program: a key that is equal only for loops whose loop functions run the same operations with the same
            constants. The key does not contain the sizes of the tensors.
        :param recorder: runs the compiled loop functions
        """
        self._tensors = tensors
        self._program = program
        self._recorder = recorder
        # the run that found the inputs of a loop function
        # None after the first call of the loop function
        self._found: Dict[Callable[[], None], Optional[_Calls]] = {}
        # every compiled loop function on the tensors of the loop
        self._runs: Dict[Callable[[], None], Callable[[], None]] = {}

    def run(self, part: Callable[[], None]) -> None:
        """
        :param part: the loop function. Every call has to pass the same method because the compiled loop function is
            stored under it.
        """
        if part in self._runs:
            self._recorder.run(self._runs[part])
            return

        tensors = list(self._tensors())
        key = self._program, part.__qualname__, _layout(tensors)
        if key in _COMPILED:
            self._runs[part] = _COMPILED[key].bound(tensors, name=part.__qualname__)
            self._recorder.run(self._runs[part])
            return

        device_type = tensors[0].device.type
        if part not in self._found:
            # makes what a loop function makes only once such as a length on the device
            _run_plain(part, device_type)
            self._found[part] = None
            return

        found = self._found[part]
        if found is None:
            found = self._found[part] = _Calls()
            with found:
                _run_plain(part, device_type)
            return

        start = time.perf_counter()
        taken = _taken(part, found, tensors)
        version = _COMPILED[key] = _Version(compiled=_compile_and_run(part, found), taken=taken)
        self._runs[part] = version.bound(tensors, name=part.__qualname__)
        seconds = time.perf_counter() - start
        print(f"compiled version {len(_COMPILED)} of {part.__qualname__} in {seconds:.1f} s", file=log.v3)

    def forget(self) -> None:
        """
        Drops the tensors of the loop. It has to be called after a tensor of the search state was replaced by another
        one. The compiled loop functions stay.
        """
        self._found.clear()
        self._runs.clear()
        self._recorder.forget()
