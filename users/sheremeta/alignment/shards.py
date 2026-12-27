from typing import List

from returnn_common.datasets_old_2022_10.interface import DatasetConfig

from i6_experiments.users.zeyer.forward_batched import _ShardedDataset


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
