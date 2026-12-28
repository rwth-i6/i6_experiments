"""Sharded MFA alignment for HuggingFace datasets, one scratch-staged shard per job."""

from functools import partial
from pathlib import Path as SysPath
from typing import Any, Dict, List, Literal, Optional, Set, Union, overload

from sisyphus import tk

from i6_experiments.users.sheremeta.alignment.mfa.core import (
    DownloadMfaModelsJob,
    EnsureMfaModelsJob,
    _align_shards,
    _merge_shards,
    _MfaAlignBase,
    _normalize_orth,
    _unique_stem,
)


_AVAILABLE_FORMATS = ("ogg", "wav", "flac", "aiff", "vorbis")


class RunMfaAlignHuggingFaceShardJob(_MfaAlignBase):
    """Align a single shard of a HuggingFace dataset split, emitting word alignments as JSONL."""

    __sis_hash_exclude__ = {**_MfaAlignBase.__sis_hash_exclude__, "after": None}

    def __init__(
        self,
        *,
        hf_dataset_dir: tk.Path,
        ensure_models_done: Optional[tk.Variable] = None,
        num_shards: int,
        shard_index: int,
        split: str = "train",
        id_column: str = "id",
        audio_column: str = "audio",
        text_column: str = "text",
        sample_rate: int = 16000,
        materialize_format: str = "ogg",
        dictionary: str = "english_us_arpa",
        acoustic_model: str = "english_us_arpa",
        mfa_config_overrides: Optional[Dict[str, Any]] = None,
        skip_missing: bool = True,
        debug: bool = False,
        after: Optional[tk.Path] = None,
        mfa_python_exe: Optional[tk.Path] = None,
        mfa_model_root: Optional[tk.Path] = None,
        aligner_options: Optional[Dict[str, Any]] = None,
    ):
        assert 0 <= shard_index < num_shards, (shard_index, num_shards)
        assert materialize_format in _AVAILABLE_FORMATS, materialize_format
        super().__init__(
            dictionary=dictionary,
            acoustic_model=acoustic_model,
            mfa_config_overrides=mfa_config_overrides,
            skip_missing=skip_missing,
            debug=debug,
            mfa_python_exe=mfa_python_exe,
            mfa_model_root=mfa_model_root,
            aligner_options=aligner_options,
        )
        self.hf_dataset_dir = hf_dataset_dir
        self.ensure_models_done = ensure_models_done
        self.num_shards = num_shards
        self.shard_index = shard_index
        self.split = split
        self.id_column = id_column
        self.audio_column = audio_column
        self.text_column = text_column
        self.sample_rate = sample_rate
        self.materialize_format = materialize_format
        # graph-only edge for concurrency capping, the path itself is never read at runtime
        self.after = after

    def _scratch_name(self) -> str:
        return f"hf_{self.shard_index}"

    def _materialize(self, corpus_dir: SysPath) -> Dict[str, str]:
        """Stage this shard's audio + transcripts into ``corpus_dir``, returning {stem: seq_tag}."""
        from datasets import Audio, load_from_disk

        corpus_dir.mkdir(parents=True, exist_ok=True)
        obj = load_from_disk(self.hf_dataset_dir.get_path())
        ds = obj[self.split] if hasattr(obj, "keys") else obj
        # contiguous so the shard -> arrow mapping stays stable across jobs
        ds = ds.shard(
            num_shards=self.num_shards, index=self.shard_index, contiguous=True
        )

        fmt = self.materialize_format
        if fmt == "ogg":
            # decode=False writes the stored ogg bytes verbatim, no decode/re-encode round trip
            ds = ds.cast_column(self.audio_column, Audio(decode=False))

            def _write_audio(row, path: SysPath) -> None:
                path.write_bytes(row[self.audio_column]["bytes"])

        else:
            import soundfile as sf

            ds = ds.cast_column(
                self.audio_column, Audio(sampling_rate=self.sample_rate)
            )
            _subtype = "PCM_16" if fmt == "wav" else None

            def _write_audio(row, path: SysPath) -> None:
                sf.write(
                    str(path),
                    row[self.audio_column]["array"],
                    self.sample_rate,
                    subtype=_subtype,
                )

        seq_tag_map: Dict[str, str] = {}
        used: Set[str] = set()
        total = len(ds)
        for i, row in enumerate(ds):
            if i % 20_000 == 0:
                print(f"materialize: {i}/{total} seqs", flush=True)
            text = _normalize_orth(str(row[self.text_column]))
            if not text:
                # mfa can't align empty transcripts, skip so the consumer drops it
                continue
            seq_tag = str(row[self.id_column])
            stem = _unique_stem(seq_tag, used)
            _write_audio(row, corpus_dir / f"{stem}.{fmt}")
            lab_file = corpus_dir / f"{stem}.lab"
            lab_file.write_text(text + "\n", encoding="utf-8")
            seq_tag_map[stem] = seq_tag
        return seq_tag_map


# the result is one file if merge_shards is True and a list of files if it is False
@overload
def align_huggingface_dataset(
    hf_dir: tk.Path,
    *,
    split: Optional[str] = ...,
    num_shards: int = ...,
    shards_per_split: Optional[Dict[str, int]] = ...,
    merge_shards: Literal[True] = ...,
    id_column: str = ...,
    audio_column: str = ...,
    text_column: str = ...,
    sample_rate: int = ...,
    materialize_format: str = ...,
    dictionary: str = ...,
    acoustic_model: str = ...,
    mfa_config_overrides: Optional[Dict[str, Any]] = ...,
    max_concurrent: Optional[int] = ...,
    alias: Optional[str] = ...,
    mfa_python_exe: Optional[tk.Path] = ...,
    mfa_model_root: Optional[tk.Path] = ...,
    aligner_options: Optional[Dict[str, Any]] = ...,
) -> tk.Path:
    ...


@overload
def align_huggingface_dataset(
    hf_dir: tk.Path,
    *,
    split: Optional[str] = ...,
    num_shards: int = ...,
    shards_per_split: Optional[Dict[str, int]] = ...,
    merge_shards: Literal[False],
    id_column: str = ...,
    audio_column: str = ...,
    text_column: str = ...,
    sample_rate: int = ...,
    materialize_format: str = ...,
    dictionary: str = ...,
    acoustic_model: str = ...,
    mfa_config_overrides: Optional[Dict[str, Any]] = ...,
    max_concurrent: Optional[int] = ...,
    alias: Optional[str] = ...,
    mfa_python_exe: Optional[tk.Path] = ...,
    mfa_model_root: Optional[tk.Path] = ...,
    aligner_options: Optional[Dict[str, Any]] = ...,
) -> List[tk.Path]:
    ...


def align_huggingface_dataset(
    hf_dir: tk.Path,
    *,
    split: Optional[str] = None,
    num_shards: int = 1,
    shards_per_split: Optional[Dict[str, int]] = None,
    merge_shards: bool = True,
    id_column: str = "id",
    audio_column: str = "audio",
    text_column: str = "text",
    sample_rate: int = 16000,
    materialize_format: str = "ogg",
    dictionary: str = "english_us_arpa",
    acoustic_model: str = "english_us_arpa",
    mfa_config_overrides: Optional[Dict[str, Any]] = None,
    max_concurrent: Optional[int] = 4,
    alias: Optional[str] = None,
    mfa_python_exe: Optional[tk.Path] = None,
    mfa_model_root: Optional[tk.Path] = None,
    aligner_options: Optional[Dict[str, Any]] = None,
) -> Union[tk.Path, List[tk.Path]]:
    """
    Aligns one or several splits of a HuggingFace dataset with MFA and writes the start and end time of every word. The
    splits are given either with ``split`` and ``num_shards`` or with ``shards_per_split``.

    :param hf_dir: folder of the dataset, written with ``save_to_disk``
    :param split: name of the only split to align
    :param num_shards: number of alignment jobs for ``split``. Each job aligns its share of the utterances.
    :param shards_per_split: number of alignment jobs for each split to align, by the name of the split. With
        ``merge_shards`` the word times of all these splits are written to one file.
    :param merge_shards: whether one more job writes the word times of all alignment jobs into a single file. If False,
        the function returns the files of the alignment jobs.
    :param id_column: name of the column with the seq tags
    :param audio_column: name of the column with the audio
    :param text_column: name of the column with the transcripts
    :param sample_rate: sample rate to which the audio is converted. It has no effect if ``materialize_format`` is
        ``ogg``, which is the default.
    :param materialize_format: format of the audio files for MFA. For ``ogg``, the audio files in the dataset are copied
        as they are, so they must be ogg files. For any other format, the audio is decoded, converted to ``sample_rate``
        and written in that format.
    :param dictionary: name of the pronunciation dictionary
    :param acoustic_model: name of the acoustic model
    :param mfa_config_overrides: MFA settings that replace the defaults
    :param max_concurrent: number of alignment jobs of a split that run at the same time. It limits the number of
        temporary files. If None, all of them can run at the same time. Another number changes the ids of the alignment
        jobs.
    :param alias: prefix for the names of the sisyphus aliases and outputs. If None, none are registered.
    :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed (see
        :func:`i6_experiments.users.sheremeta.alignment.mfa.container.get_mfa_python_exe`). If None, no image is built,
        and the jobs themselves must run in an Apptainer image with MFA.
    :param mfa_model_root: folder with the acoustic model in ``pretrained_models/acoustic`` and the pronunciation
        dictionary in ``pretrained_models/dictionary``. If None, both are downloaded (see
        :class:`i6_experiments.users.sheremeta.alignment.mfa.core.DownloadMfaModelsJob`). If ``mfa_python_exe`` is None,
        it must be None too, and the folder in the environment variable ``MFA_ROOT_DIR`` is used.
    :param aligner_options: arguments of MFA's ``PretrainedAligner``, for example its beams. The jobs fail if MFA does
        not have one of them.
    :return: gzipped JSONL file with the seq tag of each aligned utterance and its words with their start and end times
        in seconds. If ``merge_shards`` is False, the result is a list with one such file per alignment job.
    """
    if shards_per_split is None:
        assert split is not None, "split or shards_per_split is needed"
        shards_per_split = {split: num_shards}
    else:
        assert split is None and num_shards == 1, "split and num_shards cannot be given together with shards_per_split"

    ensure_models_done = None
    if mfa_python_exe is None:
        ensure_models_done = EnsureMfaModelsJob(acoustic_model=acoustic_model, dictionary=dictionary).out_done
    elif mfa_model_root is None:
        download = DownloadMfaModelsJob(mfa_python_exe, acoustic_model=acoustic_model, dictionary=dictionary)
        mfa_model_root = download.out_model_root

    alignments: List[tk.Path] = []
    for split_name, num_split_shards in shards_per_split.items():
        create_job = partial(
            RunMfaAlignHuggingFaceShardJob,
            hf_dataset_dir=hf_dir,
            ensure_models_done=ensure_models_done,
            split=split_name,
            id_column=id_column,
            audio_column=audio_column,
            text_column=text_column,
            sample_rate=sample_rate,
            materialize_format=materialize_format,
            dictionary=dictionary,
            acoustic_model=acoustic_model,
            mfa_config_overrides=mfa_config_overrides,
            mfa_python_exe=mfa_python_exe,
            mfa_model_root=mfa_model_root,
            aligner_options=aligner_options,
        )
        alignments += _align_shards(
            create_job,
            num_shards=num_split_shards,
            max_concurrent=max_concurrent,
            alias=f"{alias}/align/{split_name}" if alias else None,
            output_alias=f"{alias}/{split_name}" if alias and not merge_shards else None,
        )
    if not merge_shards:
        return alignments

    return _merge_shards(alignments, alias=alias)
