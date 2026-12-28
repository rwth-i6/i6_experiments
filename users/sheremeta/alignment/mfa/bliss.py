"""MFA integration for Bliss-format datasets (like LibriSpeech)."""

import os
import shutil
from functools import partial
from pathlib import Path as SysPath
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, overload

from sisyphus import Job, Task, tk
from i6_core.lib import corpus

from i6_experiments.users.sheremeta.alignment.mfa.core import (
    DownloadMfaModelsJob,
    EnsureMfaModelsJob,
    _align_shards,
    _merge_shards,
    _MfaAlignBase,
    _normalize_orth,
)


class PrepareMfaCorpusFromBlissJob(Job):
    """Extract audio paths and transcripts from a Bliss corpus into a TSV manifest (``utt_id \\t audio_path \\t transcript``)."""

    def __init__(self, bliss_corpus: tk.Path, max_utts: int | None = None):
        self.bliss_corpus = bliss_corpus
        self.max_utts = max_utts

        self.out_manifest = self.output_path("manifest.tsv")
        self.out_num_utts = self.output_var("num_utts")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 4, "time": 1, "gpu": 0})

    def run(self):
        c = corpus.Corpus()
        c.load(self.bliss_corpus.get_path())

        num_utts = 0
        seen_utt_ids: set[str] = set()

        with open(self.out_manifest.get_path(), "w", encoding="utf-8") as out_f:
            for segment in c.segments():
                if not segment.orth:
                    continue
                if self.max_utts is not None and num_utts >= self.max_utts:
                    break

                assert segment.recording is not None and segment.recording.audio is not None, segment.name
                audio_path = SysPath(segment.recording.audio)
                # audio stem is the downstream join key: RunMfaAlignJob maps stem -> segment.fullname() (the seq_tag)
                utt_id = audio_path.stem

                # mfa flattens everything into one corpus dir keyed by stem, so colliding stems overwrite silently
                if utt_id in seen_utt_ids:
                    raise RuntimeError(f"Duplicate utterance id {utt_id!r}")
                seen_utt_ids.add(utt_id)

                text = _normalize_orth(segment.orth)
                if "\t" in text or "\n" in text:
                    raise RuntimeError(
                        f"Transcript for {utt_id!r} contains tab/newline; unsupported by TSV"
                    )

                out_f.write(f"{utt_id}\t{audio_path}\t{text}\n")
                num_utts += 1

        self.out_num_utts.set(num_utts)


class RunMfaAlignJob(_MfaAlignBase):
    """Run MFA on a Bliss corpus staged from a TSV manifest, emitting word alignments as JSONL."""

    __sis_hash_exclude__ = {**_MfaAlignBase.__sis_hash_exclude__, "num_shards": 1, "shard_index": 0}

    def __init__(
        self,
        bliss_corpus: tk.Path,
        corpus_manifest: tk.Path,
        ensure_models_done: Optional[tk.Variable] = None,
        dictionary: str = "english_us_arpa",
        acoustic_model: str = "english_us_arpa",
        mfa_config_overrides: Optional[Dict[str, Any]] = None,
        use_symlinks: bool = True,
        skip_missing: bool = True,
        debug: bool = False,
        mfa_python_exe: Optional[tk.Path] = None,
        mfa_model_root: Optional[tk.Path] = None,
        aligner_options: Optional[Dict[str, Any]] = None,
        num_shards: int = 1,
        shard_index: int = 0,
        after: Optional[tk.Path] = None,
    ):
        """
        :param bliss_corpus: Bliss corpus with one segment per recording
        :param corpus_manifest: list of the utterances to align (see :class:`PrepareMfaCorpusFromBlissJob`)
        :param ensure_models_done: output of :class:`EnsureMfaModelsJob`, which has to finish before this job. It is
            only needed if ``mfa_python_exe`` is None.
        :param dictionary: name of the pronunciation dictionary
        :param acoustic_model: name of the acoustic model
        :param mfa_config_overrides: MFA settings that replace the defaults
        :param use_symlinks: whether the temporary folder of the job has links to the audio files in place of copies. If
            ``mfa_python_exe`` is given, the files are always copied.
        :param skip_missing: whether utterances that MFA cannot align are listed in ``missing.txt``. If False, the job
            fails.
        :param debug: whether the temporary files are kept
        :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed. If None, the
            job itself must run in the Apptainer image with MFA.
        :param mfa_model_root: folder with the acoustic model and the pronunciation dictionary. It is given if and only
            if ``mfa_python_exe`` is given.
        :param aligner_options: arguments of MFA's ``PretrainedAligner``, for example its beams
        :param num_shards: number of jobs that share the utterances of the manifest
        :param shard_index: index of this job among them, counted from 0. The job aligns every ``num_shards``-th
            utterance, starting with the one at this index.
        :param after: output of an earlier job that has to finish before this one. It limits the number of jobs that run
            at the same time and is not part of the job id.
        """
        assert 0 <= shard_index < num_shards, (shard_index, num_shards)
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
        self.bliss_corpus = bliss_corpus
        self.corpus_manifest = corpus_manifest
        self.ensure_models_done = ensure_models_done
        # with mfa_python_exe the audio is copied, the Apptainer container may not have access to the original files
        self.use_symlinks = use_symlinks and mfa_python_exe is None
        self.num_shards = num_shards
        self.shard_index = shard_index
        self.after = after

    @classmethod
    def hash(cls, parsed_args: Dict[str, Any]) -> str:
        """
        :param parsed_args: arguments of the job
        :return: hash of the arguments without ``after``
        """
        return super().hash({name: value for name, value in parsed_args.items() if name != "after"})

    def _utterances(self) -> List[Tuple[str, SysPath, str]]:
        """
        :return: the id, the audio file and the transcript of every utterance that this job aligns
        """
        with open(self.corpus_manifest.get_path(), encoding="utf-8") as f:
            rows = [line.rstrip("\n").split("\t", 2) for line in f]

        return [(utt_id, SysPath(path), text) for utt_id, path, text in rows[self.shard_index :: self.num_shards]]

    def _materialize_corpus(self, corpus_dir: SysPath) -> None:
        # mfa expects a flat corpus dir: one audio + one same-stem .lab per utt
        corpus_dir.mkdir(parents=True, exist_ok=True)
        for utt_id, audio_src, text in self._utterances():
            audio_dst = corpus_dir / audio_src.name
            lab_dst = corpus_dir / f"{utt_id}.lab"

            if not audio_dst.exists():
                if self.use_symlinks:
                    os.symlink(audio_src, audio_dst)
                else:
                    shutil.copy2(audio_src, audio_dst)

            with open(lab_dst, "w", encoding="utf-8") as lf:
                lf.write(text + "\n")

    def _build_seq_tag_map(self) -> Dict[str, str]:
        """
        :return: the seq tag of every utterance that this job aligns, by the name of its audio file without the suffix
        """
        # the corpus also has the utterances of other shards, those beyond max_utts and those without a transcript
        audio_paths = {audio_path for _utt_id, audio_path, _text in self._utterances()}

        c = corpus.Corpus()
        c.load(self.bliss_corpus.get_path())

        seq_tag_map: Dict[str, str] = {}
        for recording in c.all_recordings():
            # one segment per recording, the invariant PrepareMfaCorpusFromBlissJob relies on
            if len(recording.segments) != 1:
                raise ValueError(
                    f"Expected exactly one segment per recording (matches "
                    f"PrepareMfaCorpusFromBlissJob); got {len(recording.segments)} "
                    f"for recording {recording.fullname()!r}."
                )
            segment = recording.segments[0]
            assert recording.audio is not None, recording.fullname()
            audio_path = SysPath(recording.audio)
            if audio_path in audio_paths:
                seq_tag_map[audio_path.stem] = segment.fullname()
        assert len(seq_tag_map) == len(audio_paths), "the manifest has audio files that the corpus does not have"

        return seq_tag_map

    def _materialize(self, corpus_dir: SysPath) -> Dict[str, str]:
        self._materialize_corpus(corpus_dir)
        return self._build_seq_tag_map()


# the result is one file if merge_shards is True and a list of files if it is False
@overload
def align_bliss_corpus(
    bliss: tk.Path,
    *,
    max_utts: Optional[int] = ...,
    num_shards: int = ...,
    merge_shards: Literal[True] = ...,
    max_concurrent: Optional[int] = ...,
    dictionary: str = ...,
    acoustic_model: str = ...,
    mfa_config_overrides: Optional[Dict[str, Any]] = ...,
    use_symlinks: bool = ...,
    skip_missing: bool = ...,
    alias: Optional[str] = ...,
    mfa_python_exe: Optional[tk.Path] = ...,
    mfa_model_root: Optional[tk.Path] = ...,
    aligner_options: Optional[Dict[str, Any]] = ...,
) -> tk.Path:
    ...


@overload
def align_bliss_corpus(
    bliss: tk.Path,
    *,
    max_utts: Optional[int] = ...,
    num_shards: int = ...,
    merge_shards: Literal[False],
    max_concurrent: Optional[int] = ...,
    dictionary: str = ...,
    acoustic_model: str = ...,
    mfa_config_overrides: Optional[Dict[str, Any]] = ...,
    use_symlinks: bool = ...,
    skip_missing: bool = ...,
    alias: Optional[str] = ...,
    mfa_python_exe: Optional[tk.Path] = ...,
    mfa_model_root: Optional[tk.Path] = ...,
    aligner_options: Optional[Dict[str, Any]] = ...,
) -> List[tk.Path]:
    ...


def align_bliss_corpus(
    bliss: tk.Path,
    *,
    max_utts: Optional[int] = None,
    num_shards: int = 1,
    merge_shards: bool = True,
    max_concurrent: Optional[int] = 4,
    dictionary: str = "english_us_arpa",
    acoustic_model: str = "english_us_arpa",
    mfa_config_overrides: Optional[Dict[str, Any]] = None,
    use_symlinks: bool = True,
    skip_missing: bool = True,
    alias: Optional[str] = None,
    mfa_python_exe: Optional[tk.Path] = None,
    mfa_model_root: Optional[tk.Path] = None,
    aligner_options: Optional[Dict[str, Any]] = None,
) -> Union[tk.Path, List[tk.Path]]:
    """
    Aligns a Bliss corpus with MFA and writes the start and end time of every word.

    :param bliss: Bliss corpus with one segment per recording, for example the corpus file of one split of LibriSpeech
    :param max_utts: number of utterances to align, counted from the start of the corpus. If None, all are aligned.
    :param num_shards: number of alignment jobs. With four jobs, each one aligns every fourth utterance.
    :param merge_shards: whether one more job writes the word times of all alignment jobs into a single file. If False,
        the function returns the files of the alignment jobs.
    :param max_concurrent: number of alignment jobs that run at the same time. It limits the number of temporary files.
        If None, all of them can run at the same time.
    :param dictionary: name of the pronunciation dictionary
    :param acoustic_model: name of the acoustic model
    :param mfa_config_overrides: MFA settings that replace the defaults
    :param use_symlinks: whether the temporary folder of the job has links to the audio files in place of copies. If
        ``mfa_python_exe`` is given, the files are always copied.
    :param skip_missing: whether utterances that MFA cannot align are left out and listed in ``missing.txt``. If False,
        the job fails.
    :param alias: prefix for the names of the sisyphus aliases and outputs. If None, none are registered.
    :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed (see
        :func:`i6_experiments.users.sheremeta.alignment.mfa.container.get_mfa_python_exe`). If None, no image is built,
        and the jobs themselves must run in an Apptainer image with MFA.
    :param mfa_model_root: folder with the acoustic model in ``pretrained_models/acoustic`` and the pronunciation
        dictionary in ``pretrained_models/dictionary``. If None, both are downloaded (see
        :class:`i6_experiments.users.sheremeta.alignment.mfa.core.DownloadMfaModelsJob`). If ``mfa_python_exe`` is None,
        it must be None too, and the folder in the environment variable ``MFA_ROOT_DIR`` is used.
    :param aligner_options: arguments of MFA's ``PretrainedAligner``, for example its beams. The job fails if MFA does
        not have one of them.
    :return: gzipped JSONL file with the seq tag of each aligned utterance and its words with their start and end times
        in seconds. If ``merge_shards`` is False, the result is a list with one such file per alignment job.
    """
    ensure_models_done = None
    if mfa_python_exe is None:
        ensure_models_done = EnsureMfaModelsJob(acoustic_model=acoustic_model, dictionary=dictionary).out_done
    elif mfa_model_root is None:
        download = DownloadMfaModelsJob(mfa_python_exe, acoustic_model=acoustic_model, dictionary=dictionary)
        mfa_model_root = download.out_model_root
    prep = PrepareMfaCorpusFromBlissJob(bliss_corpus=bliss, max_utts=max_utts)
    create_job = partial(
        RunMfaAlignJob,
        bliss_corpus=bliss,
        corpus_manifest=prep.out_manifest,
        ensure_models_done=ensure_models_done,
        dictionary=dictionary,
        acoustic_model=acoustic_model,
        mfa_config_overrides=mfa_config_overrides,
        use_symlinks=use_symlinks,
        skip_missing=skip_missing,
        mfa_python_exe=mfa_python_exe,
        mfa_model_root=mfa_model_root,
        aligner_options=aligner_options,
    )

    # a single alignment job needs no merge job
    if num_shards == 1 and merge_shards:
        align = create_job()
        if alias:
            align.add_alias(alias)
            tk.register_output(f"{alias}/word_alignments.jsonl.gz", align.out_alignments)
        return align.out_alignments

    alignments = _align_shards(
        create_job,
        num_shards=num_shards,
        max_concurrent=max_concurrent,
        alias=f"{alias}/align" if alias else None,
        output_alias=None if merge_shards else alias,
    )
    if not merge_shards:
        return alignments

    return _merge_shards(alignments, alias=alias)
