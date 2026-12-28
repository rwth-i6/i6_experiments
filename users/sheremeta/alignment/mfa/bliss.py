"""MFA integration for Bliss-format datasets (like LibriSpeech)."""

import os
import shutil
from pathlib import Path as SysPath
from typing import Any, Dict, List, Optional, Tuple

from sisyphus import Job, Task, tk
from i6_core.lib import corpus

from i6_experiments.users.sheremeta.alignment.mfa.core import (
    DownloadMfaModelsJob,
    EnsureMfaModelsJob,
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
    ):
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

    def _utterances(self) -> List[Tuple[str, SysPath, str]]:
        """
        :return: the id, the audio file and the transcript of every utterance that this job aligns
        """
        with open(self.corpus_manifest.get_path(), encoding="utf-8") as f:
            rows = [line.rstrip("\n").split("\t", 2) for line in f]

        return [(utt_id, SysPath(path), text) for utt_id, path, text in rows]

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
        # the corpus also has the utterances beyond max_utts and those without a transcript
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


def align_bliss_corpus(
    bliss: tk.Path,
    *,
    max_utts: Optional[int] = None,
    dictionary: str = "english_us_arpa",
    acoustic_model: str = "english_us_arpa",
    mfa_config_overrides: Optional[Dict[str, Any]] = None,
    use_symlinks: bool = True,
    skip_missing: bool = True,
    alias: Optional[str] = None,
    mfa_python_exe: Optional[tk.Path] = None,
    mfa_model_root: Optional[tk.Path] = None,
    aligner_options: Optional[Dict[str, Any]] = None,
) -> tk.Path:
    """Main pipeline for aligning a Bliss dataset."""
    ensure_models_done = None
    if mfa_python_exe is None:
        ensure_models_done = EnsureMfaModelsJob(acoustic_model=acoustic_model, dictionary=dictionary).out_done
    elif mfa_model_root is None:
        download = DownloadMfaModelsJob(mfa_python_exe, acoustic_model=acoustic_model, dictionary=dictionary)
        mfa_model_root = download.out_model_root
    prep = PrepareMfaCorpusFromBlissJob(bliss_corpus=bliss, max_utts=max_utts)
    align = RunMfaAlignJob(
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
    if alias:
        align.add_alias(alias)
        tk.register_output(f"{alias}/word_alignments.jsonl.gz", align.out_alignments)
    return align.out_alignments
