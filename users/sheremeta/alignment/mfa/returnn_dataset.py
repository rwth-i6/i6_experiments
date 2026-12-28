import gzip
from pathlib import Path as SysPath
from typing import Any, Dict, Iterator, List, Literal, Optional, Set, Tuple, Union, overload

import numpy as np
from sisyphus import tk

from i6_core.util import instanciate_delayed
from returnn_common.datasets_old_2022_10.interface import DatasetConfig

from i6_experiments.users.sheremeta.alignment.mfa.container import get_mfa_python_exe
from i6_experiments.users.sheremeta.alignment.mfa.core import (
    DownloadMfaModelsJob,
    MergeWordAlignmentStoresJob,
    MfaWordStoreToTranscriptWordTimeHdfJob,
    _add_returnn_to_path,
    _MfaAlignBase,
    _normalize_orth,
    _unique_stem,
)
from i6_experiments.users.sheremeta.alignment.shards import split_dataset
from i6_experiments.users.sheremeta.datasets.fixed_alignment import AUDIO_KEY, TRANSCRIPT_KEY
from i6_experiments.users.zeyer.recog_batched import MergeSearchOutputShardsJob


def _sample_rates(options: Union[Dict[str, Any], list, tuple]) -> Set[int]:
    """
    :param options: RETURNN options of a dataset or a part of them
    :return: every sample rate in the options, also in those of the datasets that the dataset reads from
    """
    rates: Set[int] = set()
    for key, value in options.items() if isinstance(options, dict) else enumerate(options):
        if isinstance(value, (dict, list, tuple)):
            rates |= _sample_rates(value)
        elif key in ("sample_rate", "sampling_rate") and value is not None:
            rates.add(value)

    return rates


def _read_utterances(dataset_options: Dict[str, Any], audio_key: str) -> Iterator[Tuple[str, np.ndarray, str]]:
    """
    :param dataset_options: RETURNN options of a dataset
    :param audio_key: the data key of the waveform
    :return: the seq tag, the waveform and the transcript of every utterance
    """
    from returnn.config import Config, set_global_config
    from returnn.datasets import init_dataset
    from returnn.log import log

    config = Config({"log_verbosity": 4})
    set_global_config(config)
    log.init_by_config(config)
    dataset = init_dataset(instanciate_delayed(dataset_options))
    dataset.init_seq_order(epoch=1)

    keys = list(dataset.get_data_keys())
    if TRANSCRIPT_KEY not in keys:
        raise ValueError(f"no transcript {TRANSCRIPT_KEY!r} among the data keys {keys} of the dataset")

    index = 0
    while dataset.is_less_than_num_seqs(index):
        dataset.load_seqs(index, index + 1)
        seq_tag = dataset.get_tag(index)
        audio, transcript = dataset.get_data(index, audio_key), dataset.get_data(index, TRANSCRIPT_KEY)
        if audio.size != len(audio) or transcript.ndim > 0:
            raise ValueError(
                f"{seq_tag}: MFA takes a waveform and one string, {audio_key!r} has the shape {audio.shape} and "
                f"{TRANSCRIPT_KEY!r} the shape {transcript.shape}"
            )
        yield seq_tag, audio.reshape(-1), str(transcript)
        index += 1


class RunMfaAlignReturnnDatasetJob(_MfaAlignBase):
    """
    Aligns the utterances of a RETURNN dataset with MFA. The outputs are the word alignments as JSONL and the
    transcripts as a TextDict.
    """

    def __init__(
        self,
        *,
        dataset: Dict[str, Any],
        mfa_python_exe: tk.Path,
        mfa_model_root: tk.Path,
        dictionary: str = "english_us_arpa",
        acoustic_model: str = "english_us_arpa",
        audio_key: str = AUDIO_KEY,
        sample_rate: int = 16000,
        aligner_options: Optional[Dict[str, Any]] = None,
        mfa_config_overrides: Optional[Dict[str, Any]] = None,
    ):
        """
        :param dataset: RETURNN options of a dataset that returns the waveform of each utterance, and its transcript as
            one string under the data key ``raw``
        :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed (see
            :func:`get_mfa_python_exe`)
        :param mfa_model_root: folder with the acoustic model in ``pretrained_models/acoustic`` and the pronunciation
            dictionary in ``pretrained_models/dictionary`` (see :class:`DownloadMfaModelsJob`)
        :param dictionary: name of the pronunciation dictionary
        :param acoustic_model: name of the acoustic model
        :param audio_key: the data key of the waveform
        :param sample_rate: sample rate of the waveform. The job fails if the options of the dataset have another one.
        :param aligner_options: arguments of MFA's ``PretrainedAligner``, for example its beams. The job fails if MFA
            does not have one of them.
        :param mfa_config_overrides: MFA settings that replace the defaults
        """
        other_rates = _sample_rates(dataset) - {sample_rate}
        assert not other_rates, f"sample_rate is {sample_rate}, but the options of the dataset have {other_rates}"

        super().__init__(
            dictionary=dictionary,
            acoustic_model=acoustic_model,
            mfa_config_overrides=mfa_config_overrides,
            skip_missing=True,
            debug=False,
            mfa_python_exe=mfa_python_exe,
            mfa_model_root=mfa_model_root,
            aligner_options=aligner_options,
        )
        self.dataset = dataset
        self.audio_key = audio_key
        self.sample_rate = sample_rate

        self.out_transcripts = self.output_path("transcripts.py.gz")

    def _materialize(self, corpus_dir: SysPath) -> Dict[str, str]:
        """
        Writes the audio and the transcript of every utterance in the format that MFA reads, and all transcripts to a
        TextDict.

        :param corpus_dir: folder from which MFA reads the audio and the transcripts
        :return: mapping from the file name of each utterance (without extension) to its seq tag
        """
        import soundfile

        _add_returnn_to_path()
        corpus_dir.mkdir()
        seq_tags: Dict[str, str] = {}
        used: Set[str] = set()
        with gzip.open(self.out_transcripts.get_path(), "wt", encoding="utf-8") as f:
            f.write("{\n")
            for seq_tag, audio, transcript in _read_utterances(self.dataset, self.audio_key):
                f.write(f"{seq_tag!r}: {transcript!r},\n")
                text = _normalize_orth(transcript)
                # mfa can't align empty transcripts
                if not text:
                    continue

                stem = _unique_stem(seq_tag, used)
                soundfile.write(corpus_dir / f"{stem}.wav", audio, self.sample_rate, subtype="PCM_16")
                (corpus_dir / f"{stem}.lab").write_text(text + "\n", encoding="utf-8")
                seq_tags[stem] = seq_tag
            f.write("}\n")

        return seq_tags


def _word_time_hdf(alignments: tk.Path, transcripts: tk.Path, *, sample_rate: int, alias: Optional[str]) -> tk.Path:
    """
    :param alignments: gzipped JSONL file with the words that MFA aligned and their start and end times
    :param transcripts: TextDict with the transcript of every utterance
    :param sample_rate: sample rate of the waveform
    :param alias: prefix for the names of the sisyphus outputs. If None, none are registered.
    :return: the word-time HDF of the utterances whose aligned words match the transcript
    """
    word_times = MfaWordStoreToTranscriptWordTimeHdfJob(
        alignments, transcripts, sample_rate=sample_rate, skip_mismatches=True
    )
    if alias:
        tk.register_output(f"{alias}/word_times.hdf", word_times.out_hdf)
        tk.register_output(f"{alias}/summary.txt", word_times.out_summary)

    return word_times.out_hdf


# the result is one word-time HDF if merge_shards is True and a list of word-time HDFs if it is False
@overload
def mfa_align_dataset(
    dataset: DatasetConfig,
    *,
    num_shards: int = ...,
    merge_shards: Literal[True] = ...,
    mfa_python_exe: Optional[tk.Path] = ...,
    mfa_model_root: Optional[tk.Path] = ...,
    dictionary: str = ...,
    acoustic_model: str = ...,
    sample_rate: int = ...,
    aligner_options: Optional[Dict[str, Any]] = ...,
    mfa_config_overrides: Optional[Dict[str, Any]] = ...,
    alias: Optional[str] = ...,
) -> tk.Path:
    ...


@overload
def mfa_align_dataset(
    dataset: DatasetConfig,
    *,
    num_shards: int = ...,
    merge_shards: Literal[False],
    mfa_python_exe: Optional[tk.Path] = ...,
    mfa_model_root: Optional[tk.Path] = ...,
    dictionary: str = ...,
    acoustic_model: str = ...,
    sample_rate: int = ...,
    aligner_options: Optional[Dict[str, Any]] = ...,
    mfa_config_overrides: Optional[Dict[str, Any]] = ...,
    alias: Optional[str] = ...,
) -> List[tk.Path]:
    ...


def mfa_align_dataset(
    dataset: DatasetConfig,
    *,
    num_shards: int = 1,
    merge_shards: bool = True,
    mfa_python_exe: Optional[tk.Path] = None,
    mfa_model_root: Optional[tk.Path] = None,
    dictionary: str = "english_us_arpa",
    acoustic_model: str = "english_us_arpa",
    sample_rate: int = 16000,
    aligner_options: Optional[Dict[str, Any]] = None,
    mfa_config_overrides: Optional[Dict[str, Any]] = None,
    alias: Optional[str] = None,
) -> Union[tk.Path, List[tk.Path]]:
    """
    Aligns the main dataset with MFA and writes the start and end time of every transcript word. Utterances that MFA
    cannot align and utterances whose aligned words do not match the transcript are left out. The summary file has the
    number of both.

    :param dataset: dataset that returns the waveform of each utterance as its default input, and the transcript as one
        string under the data key ``raw``. For a training dataset, pass the result of its ``copy_train_as_static()``.
    :param num_shards: number of alignment jobs. Each job writes the audio of its utterances to the folder for temporary
        files.
    :param merge_shards: whether the word times of all alignment jobs are written into a single word-time HDF. If False,
        the function returns one word-time HDF per alignment job, each with a summary file of its own.
    :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed. If None, an
        Apptainer image with MFA is built (see :func:`get_mfa_python_exe`).
    :param mfa_model_root: folder with the acoustic model in ``pretrained_models/acoustic`` and the pronunciation
        dictionary in ``pretrained_models/dictionary``. If None, both are downloaded (see
        :class:`i6_experiments.users.sheremeta.alignment.mfa.core.DownloadMfaModelsJob`).
    :param dictionary: name of the pronunciation dictionary
    :param acoustic_model: name of the acoustic model
    :param sample_rate: sample rate of the waveform. It has to be the one in the options of the dataset, if they have
        one.
    :param aligner_options: arguments of MFA's ``PretrainedAligner``, for example its beams. ``retry_beam`` is 400 if it
        is not among them. The alignment jobs fail if MFA does not have one of them.
    :param mfa_config_overrides: MFA settings that replace the defaults
    :param alias: prefix for the names of the sisyphus aliases and outputs. If None, none are registered.
    :return: the word-time HDF (see
        :func:`i6_experiments.users.sheremeta.alignment.mfa.core.transcript_word_times_hdf`). If ``merge_shards`` is
        False, the result is a list with one word-time HDF per alignment job. Both forms are the input of
        :class:`i6_experiments.users.sheremeta.datasets.postprocessors.mfa.MfaAlignmentPostprocessorV1`.
    """
    audio_key = dataset.get_default_input()
    assert audio_key, "the default input of the dataset is the waveform"

    if mfa_python_exe is None:
        mfa_python_exe = get_mfa_python_exe()
    if mfa_model_root is None:
        download = DownloadMfaModelsJob(mfa_python_exe, acoustic_model=acoustic_model, dictionary=dictionary)
        mfa_model_root = download.out_model_root

    shards = []
    for index, shard in enumerate(split_dataset(dataset, num_shards)):
        job = RunMfaAlignReturnnDatasetJob(
            dataset=shard.get_main_dataset(),
            mfa_python_exe=mfa_python_exe,
            mfa_model_root=mfa_model_root,
            dictionary=dictionary,
            acoustic_model=acoustic_model,
            audio_key=audio_key,
            sample_rate=sample_rate,
            aligner_options={"retry_beam": 400, **(aligner_options or {})},
            mfa_config_overrides=mfa_config_overrides,
        )
        if alias:
            job.add_alias(f"{alias}/align/shard_{index:04d}_of_{num_shards:04d}")
        shards.append(job)

    if not merge_shards:
        return [
            _word_time_hdf(
                shard.out_alignments,
                shard.out_transcripts,
                sample_rate=sample_rate,
                alias=f"{alias}/shard_{index:04d}_of_{num_shards:04d}" if alias else None,
            )
            for index, shard in enumerate(shards)
        ]

    return _word_time_hdf(
        MergeWordAlignmentStoresJob([shard.out_alignments for shard in shards]).out_store,
        MergeSearchOutputShardsJob([shard.out_transcripts for shard in shards]).out_search_results,
        sample_rate=sample_rate,
        alias=alias,
    )
