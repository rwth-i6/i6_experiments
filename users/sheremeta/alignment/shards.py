import contextlib
from typing import Iterator, List, Sequence

import h5py
from sisyphus import Job, Task, tk

from returnn_common.datasets_old_2022_10.interface import DatasetConfig

from i6_experiments.users.zeyer.forward_batched import _ShardedDataset

# the datasets of an HDF with one row per utterance or per frame
_HDF_ROWS = ("inputs", "seqLengths", "seqTags")
# the attributes of an HDF that count its utterances and frames, with the dataset whose rows they count
_HDF_COUNTS = {"numSeqs": "seqTags", "numTimesteps": "inputs"}
# rows of a dataset that are copied at a time
_HDF_COPY_ROWS = 1 << 24


def split_dataset(dataset: DatasetConfig, num_shards: int) -> List[DatasetConfig]:
    """
    Splits the main dataset into shards of about equal duration, cut from one random order of its utterances.

    :param dataset: the dataset
    :param num_shards: number of shards, a single one is the dataset itself
    :return: the shards
    """
    if num_shards == 1:
        return [dataset]

    return [
        _ShardedDataset(dataset, num_shards=num_shards, shard_index=index, seq_ordering="random")
        for index in range(num_shards)
    ]


def _hdf_dataset(hdf: h5py.File, name: str) -> h5py.Dataset:
    """
    :param hdf: an open HDF
    :param name: name of a dataset in it
    :return: the dataset
    """
    dataset = hdf[name]
    assert isinstance(dataset, h5py.Dataset), (hdf.filename, name)

    return dataset


def merge_hdf_shards(shard_paths: Sequence[str], merged_path: str) -> int:
    """
    Writes the utterances of several HDFs into one HDF of the same layout.

    :param shard_paths: paths of the HDFs. Each holds one data stream in the layout of RETURNN's ``SimpleHDFWriter``.
    :param merged_path: path of the HDF to write
    :return: number of utterances in the written HDF
    """
    with contextlib.ExitStack() as stack:
        shards = [stack.enter_context(h5py.File(path, "r")) for path in shard_paths]
        merged = stack.enter_context(h5py.File(merged_path, "w"))
        for path, shard in zip(shard_paths, shards):
            assert set(shard) == {*_HDF_ROWS, "labels"}, f"{path} holds other data than one stream: {sorted(shard)}"

        # the labels and the sizes of the data are the same in every shard
        shards[0].copy("labels", merged)
        for name, value in shards[0].attrs.items():
            if name in _HDF_COUNTS:
                merged.attrs[name] = sum(_hdf_dataset(shard, _HDF_COUNTS[name]).shape[0] for shard in shards)
            else:
                assert all(shard.attrs[name] == value for shard in shards), f"the shards differ in {name}"
                merged.attrs[name] = value

        for name in _HDF_ROWS:
            parts = [_hdf_dataset(shard, name) for shard in shards]
            num_rows = sum(part.shape[0] for part in parts)
            dataset = merged.create_dataset(name, shape=(num_rows, *parts[0].shape[1:]), dtype=parts[0].dtype)
            row = 0
            for part in parts:
                for start in range(0, part.shape[0], _HDF_COPY_ROWS):
                    rows = part[start : start + _HDF_COPY_ROWS]
                    dataset[row : row + len(rows)] = rows
                    row += len(rows)

        seq_tags = _hdf_dataset(merged, "seqTags")[...].tolist()
        assert len(set(seq_tags)) == len(seq_tags), "an utterance is in more than one shard"

        return len(seq_tags)


class MergeHdfShardsJob(Job):
    """
    Writes the HDFs of the shards of a dataset into one HDF.
    """

    def __init__(self, shards: Sequence[tk.Path]):
        """
        :param shards: the HDF of every shard. Each holds one data stream in the layout of RETURNN's
            ``SimpleHDFWriter``.
        """
        self.shards = list(shards)

        self.out_hdf = self.output_path("merged.hdf")
        self.out_num_seqs = self.output_var("num_seqs")

    def tasks(self) -> Iterator[Task]:
        """
        :return: the merge task
        """
        yield Task("run", rqmt={"cpu": 1, "mem": 4, "time": 2, "gpu": 0})

    def run(self) -> None:
        """
        Writes the HDF and the number of its utterances.
        """
        shard_paths = [shard.get_path() for shard in self.shards]
        self.out_num_seqs.set(merge_hdf_shards(shard_paths, self.out_hdf.get_path()))
