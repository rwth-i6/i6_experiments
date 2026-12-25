import contextlib
from typing import Callable, Dict, Iterator, Optional, Union

import torch

from returnn.log import log
from returnn.tensor import Tensor


def assign(target: Tensor, value: Union[Tensor, int, float], *, indices: Optional[Tensor] = None) -> None:
    """
    Writes the value of a loop state after a step into the storage of the state, the boundary of a recorded step.

    :param target: the state, whose storage keeps its place from step to step
    :param value: its value after the step, over the dims of the target or some of them, or one number for all of it
    :param indices: [part] the entries of one dim of the target the value is for, each of them once and with that dim
        as sparse dim. The value then has all dims of the target, the part in place of that one. None for all entries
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
    Runs its body on another stream, after the work of the current one so far and before the work that follows there.

    :param stream: the other stream
    :param device_type: the device whose autocast the body keeps, without the cache of its casts
    """
    current = torch.cuda.current_stream()
    amp, dtype = torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)

    stream.wait_stream(current)
    with torch.cuda.stream(stream), torch.autocast(device_type, dtype=dtype, enabled=amp, cache_enabled=False):
        yield
    current.wait_stream(stream)


def _recorded(step: Callable[[], None]) -> Optional[torch.cuda.CUDAGraph]:
    """
    Records a step on the current stream, where it ran before. The recording itself computes nothing.

    :param step: writes its results into storage that stays
    :return: the graph, None where the recording failed, which the log says
    """
    graph = torch.cuda.CUDAGraph()
    # only the message stays, the error would keep the graph and the tensors of the step
    failure: Optional[str] = None

    # torch.cuda.graph would empty the allocator cache the rest of the train step reuses
    # and other threads of the trainer may call into cuda meanwhile, only this one must not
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
    """A loop step on state that keeps its storage, the state written back through :func:`assign` by every step."""

    def __init__(self, step: Callable[[], None], reset: Callable[[], None], *, record: bool, device_type: str):
        """
        Records the step where asked, after one warm-up step, the state reset before and after it.

        :param step: computes the state after the step from the state and writes it into the storage of the state
        :param reset: writes the state before the first step into the storage
        :param record: whether the step is recorded into a CUDA graph, which wants the state on cuda
        :param device_type: the device the state lives on, whose autocast the recorded step keeps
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
        Resets the state and runs the step the given number of times, from the graph where it was recorded.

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
    Runs the parts of a loop on state that keeps its storage, which every part writes back through :func:`assign`. Where
    the parts are recorded, the first call of a part runs it as it is, the second call records it into a CUDA graph and
    replays it, and all later calls replay it.
    """

    def __init__(self, *, record: bool):
        """
        :param record: whether the parts are recorded, which wants the state on cuda
        """
        self._stream = torch.cuda.Stream() if record else None
        # per part what its next call runs, None where that call records it first
        self._runs: Dict[Callable[[], None], Optional[Callable[[], None]]] = {}

        if record:
            # gives back what the allocator still holds of the dropped recordings of other loops
            torch.cuda.empty_cache()

    def run(self, part: Callable[[], None]) -> None:
        """
        :param part: computes values from the state and writes them into its storage, the same method in every call
        """
        if self._stream is None:
            part()
            return

        if part not in self._runs:
            # what a part makes once and keeps, such as a length on the device, must not belong to its recording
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
        """Drops the recordings, for state that got other storage."""
        self._runs.clear()
