import contextlib
from typing import Callable, Dict, Iterator, Optional, Union

import torch

from returnn.log import log
from returnn.tensor import Tensor


def assign(target: Tensor, value: Union[Tensor, int, float], *, indices: Optional[Tensor] = None) -> None:
    """
    Writes the value of a loop state after a step into the storage of the state. A recorded step ends with it.

    :param target: the state. Its storage stays in place from step to step.
    :param value: its value after the step. It is one number or a tensor over some or all dims of the target.
    :param indices: [part] the entries that get the value. Their sparse dim is the dim of the target they belong to. No
        entry comes twice. The value then has all dims of the target with the part in place of that dim. With None all
        entries get the value.
    """
    raw = target.raw_tensor
    assert isinstance(raw, torch.Tensor), f"the state {target} has no storage of its own"

    if indices is not None:
        assert isinstance(value, Tensor), "some entries of a state take a tensor"
        assert indices.sparse_dim in target.dims, f"{indices} names no entries of {target}"

        (part_dim,) = indices.dims
        axis = target.dims.index(indices.sparse_dim)
        part = value.copy_compatible_to_dims_raw([*target.dims[:axis], part_dim, *target.dims[axis + 1 :]])
        raw.index_copy_(axis, indices.copy_compatible_to_dims_raw([part_dim]).long(), part.to(raw.dtype))
    elif isinstance(value, Tensor):
        raw.copy_(value.copy_compatible_to_dims_raw(target.dims))
    else:
        raw.fill_(value)


@contextlib.contextmanager
def _on_stream(stream: torch.cuda.Stream, device_type: str) -> Iterator[None]:
    """
    Runs its body on another stream after the earlier work of the current stream and before the later work there. The
    body keeps the autocast without the cache of its casts.

    :param stream: the other stream
    :param device_type: the device type of the autocast
    """
    current = torch.cuda.current_stream()
    amp, dtype = torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)

    stream.wait_stream(current)
    with torch.cuda.stream(stream), torch.autocast(device_type, dtype=dtype, enabled=amp, cache_enabled=False):
        yield
    current.wait_stream(stream)


def _recorded(step: Callable[[], None]) -> Optional[torch.cuda.CUDAGraph]:
    """
    Records a step on the current stream. The step must have run there before. The recording itself computes nothing.

    :param step: writes its results into storage that stays
    :return: the graph or None if the recording failed. The log then gives the error.
    """
    graph = torch.cuda.CUDAGraph()
    # keep only the message because the error would keep the graph and the tensors of the step
    failure: Optional[str] = None

    # torch.cuda.graph would empty the allocator cache that the rest of the train step reuses
    # other threads of the trainer may call into cuda meanwhile and only this one must not
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        step()
    except RuntimeError as error:
        failure = str(error)
    try:
        graph.capture_end()
    except RuntimeError as error:
        failure = failure or str(error)

    if failure is not None:
        name = getattr(step, "__qualname__", repr(step))
        print(f"{name} runs as it is, its recording failed: {failure}", file=log.v2)
        return None

    return graph


class GraphStep:
    """Runs a loop step on state that keeps its storage. Every step writes the state back through :func:`assign`."""

    def __init__(self, step: Callable[[], None], reset: Callable[[], None], *, record: bool, device_type: str):
        """
        Records the step if asked. One warm-up step runs first. The state is reset before and after it.

        :param step: computes the state after the step from the state and writes it into the storage of the state
        :param reset: writes the state before the first step into the storage
        :param record: whether to record the step into a CUDA graph. The state must be on cuda.
        :param device_type: the device the state lives on. The recorded step keeps the autocast of this device.
        """
        self._step = step
        self._reset = reset
        self.graph: Optional[torch.cuda.CUDAGraph] = None

        if record:
            with _on_stream(torch.cuda.Stream(), device_type):
                reset()
                step()
                reset()
                self.graph = _recorded(step)

    def run(self, steps: int) -> None:
        """
        Resets the state and runs the step the given number of times. A recorded step is replayed from its graph.

        :param steps: iterations of the loop
        """
        self._reset()
        for _ in range(steps):
            if self.graph is None:
                self._step()
            else:
                self.graph.replay()


class GraphRecorder:
    """
    Runs the parts of a loop on state that keeps its storage. Every part writes the state back through :func:`assign`.

    With recording the first call of a part runs it as it is. The second call records it into a CUDA graph and replays
    it. All later calls replay it.
    """

    def __init__(self, *, record: bool):
        """
        :param record: whether to record the parts. The state must be on cuda.
        """
        self._stream = torch.cuda.Stream() if record else None
        # what the next call of a part runs
        # None if that call records the part first
        self._runs: Dict[Callable[[], None], Optional[Callable[[], None]]] = {}

        if record:
            # gives back what the allocator still holds of the dropped recordings of other loops
            torch.cuda.empty_cache()

    def run(self, part: Callable[[], None]) -> None:
        """
        :param part: computes values from the state and writes them into its storage. Every call takes the same method.
        """
        if self._stream is None:
            part()
            return

        if part not in self._runs:
            # the recording must not hold what a part makes only once such as a length on the device
            with _on_stream(self._stream, "cuda"):
                part()
            self._runs[part] = None
            return

        run = self._runs[part]
        if run is None:
            with _on_stream(self._stream, "cuda"):
                graph = _recorded(part)
            run = self._runs[part] = part if graph is None else graph.replay
        run()

    def forget(self) -> None:
        """Drops the recordings after the state got other storage."""
        self._runs.clear()
