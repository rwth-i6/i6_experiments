import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path as SysPath
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from sisyphus import Job, Task, tk

import i6_experiments
from i6_experiments.users.sheremeta.text.text_dict import read_text_dict
from i6_experiments.users.zeyer.tools_paths import get_returnn_root

ws_reg = re.compile(r"\s+")
_STEM_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")

# the parts of a word between punctuation, the only places MFA splits it at
_WORD_PARTS = re.compile(r"[^\W_]+")
_UNK = "<unk>"

_HELPER_SCRIPT = SysPath(__file__).parent / "mfa_pipeline_helper.py"
# the value of MFA_ROOT_DIR in the Apptainer image
_IMAGE_MFA_ROOT = SysPath("/opt/mfa")

_DEFAULT_MFA_OVERRIDES: Dict[str, Any] = {
    "NUM_JOBS": 16,
    "AUTO_SERVER": True,
    "BLAS_NUM_THREADS": 1,  # keep blas single-threaded since mfa parallelizes across NUM_JOBS
    "CLEANUP_TEXTGRIDS": False,
    "DATABASE_LIMITED_MODE": True,
    "DEBUG": False,
    "OVERWRITE": False,
    "QUIET": False,
    "SEED": 0,
    "SINGLE_SPEAKER": True,  # one utterance per file, so skip cross-utterance speaker grouping
    "USE_MP": True,
    "USE_POSTGRES": True,
    "USE_THREADING": True,
    "VERBOSE": False,
}


def _resolve_container_python() -> str:
    # mfa is pinned to python3.10 in the apptainer image, distinct from the host venv running this job
    return subprocess.check_output(["which", "python3.10"], text=True).strip()


def _normalize_orth(text: str) -> str:
    return ws_reg.sub(" ", text.strip())


def _unique_stem(seq_tag: str, used: Set[str]) -> str:
    """Generate a filename-safe, collision-free stem for a sequence tag."""
    # cap length to stay under filesystem name limits once the format suffix is appended
    base = (_STEM_UNSAFE.sub("_", seq_tag).strip("._") or "seq")[:180]
    stem = base
    i = 1
    while stem in used:
        i += 1
        stem = f"{base}_{i}"
    used.add(stem)
    return stem


def _merge_jsonl_gz(inputs: List[str], output: str) -> int:
    """Concatenate JSONL.gz alignment shards, raising on a duplicate seq_tag."""
    seen: Set[str] = set()
    n = 0
    with gzip.open(output, "wt", encoding="utf-8") as out_f:
        for path in inputs:
            with gzip.open(path, "rt", encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    tag = json.loads(line)["seq_tag"]
                    if tag in seen:
                        raise RuntimeError(f"duplicate seq_tag across shards: {tag!r}")
                    seen.add(tag)
                    out_f.write(line + "\n")
                    n += 1
    return n


class EnsureMfaModelsJob(Job):
    """Download and cache the MFA acoustic and dictionary models so concurrent align jobs don't race to fetch them."""

    def __init__(
        self,
        acoustic_model: str = "english_us_arpa",
        dictionary: str = "english_us_arpa",
    ):
        self.acoustic_model = acoustic_model
        self.dictionary = dictionary
        self.out_done = self.output_var("done")

    def tasks(self):
        # must run as a mini_task on the local (login-node) engine, which has network for the mfa
        # model download fallback when a model is not baked into the container
        yield Task("run", rqmt={"cpu": 1, "mem": 2, "time": 1, "gpu": 0}, mini_task=True)

    def run(self):
        canonical_root = SysPath(os.environ["MFA_ROOT_DIR"])
        canonical_root.mkdir(parents=True, exist_ok=True)

        for model_type, model_name in (
            ("acoustic", self.acoustic_model),
            ("dictionary", self.dictionary),
        ):
            dst_dir = canonical_root / "pretrained_models" / model_type
            if dst_dir.exists() and any(dst_dir.glob(f"{model_name}.*")):
                continue
            dst_dir.mkdir(parents=True, exist_ok=True)

            sif_dir = _IMAGE_MFA_ROOT / "pretrained_models" / model_type
            sif_matches = (
                list(sif_dir.glob(f"{model_name}.*")) if sif_dir.exists() else []
            )
            if sif_matches:
                # prefer the image-baked model to avoid a network download on every fresh root
                shutil.copy2(sif_matches[0], dst_dir / sif_matches[0].name)
            else:
                env = os.environ.copy()
                env["MFA_ROOT_DIR"] = str(canonical_root)
                subprocess.check_call(
                    ["mfa", "model", "download", model_type, model_name],
                    env=env,
                )

            if not any(dst_dir.glob(f"{model_name}.*")):
                raise RuntimeError(
                    f"Failed to bootstrap MFA {model_type} model {model_name!r} into {dst_dir}; "
                    f"tried SIF-baked copy and mfa model download."
                )

        self.out_done.set(True)


def _mfa_environment(scratch: SysPath) -> Dict[str, str]:
    """
    :param scratch: temporary folder of the job
    :return: environment variables for running MFA, with ``mfa_root`` in the temporary folder as ``MFA_ROOT_DIR``
    """
    mfa_root = str(scratch / "mfa_root")
    # MFA must not import the Python packages of the job
    env = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "PYTHONHOME")}
    # the postgres server of MFA needs a locale that is installed in the image
    env.update(PYTHONNOUSERSITE="1", LC_ALL="C.UTF-8", TMPDIR=str(scratch))
    # the image sets MFA_ROOT_DIR, only a variable with the prefix APPTAINERENV_ replaces that value
    env.update(MFA_ROOT_DIR=mfa_root, APPTAINERENV_MFA_ROOT_DIR=mfa_root)

    return env


class DownloadMfaModelsJob(Job):
    """
    Downloads the newest version of an acoustic model and of a pronunciation dictionary from MFA's repository. The job
    runs on the machine of the sisyphus manager, which needs internet access.
    """

    def __init__(self, mfa_python_exe: tk.Path, *, acoustic_model: str, dictionary: str):
        """
        :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed (see
            :func:`i6_experiments.users.sheremeta.alignment.mfa.container.get_mfa_python_exe`)
        :param acoustic_model: name of the acoustic model
        :param dictionary: name of the pronunciation dictionary
        """
        self.mfa_python_exe = mfa_python_exe
        self.acoustic_model = acoustic_model
        self.dictionary = dictionary
        self.out_model_root = self.output_path("mfa_root", directory=True)

    def tasks(self) -> Iterator[Task]:
        """
        :return: the download task
        """
        yield Task("run", mini_task=True)

    def run(self) -> None:
        """
        Downloads the acoustic model and the pronunciation dictionary to a temporary folder and copies them to the
        output, since the Apptainer container may not have access to the output folder.
        """
        with tempfile.TemporaryDirectory(prefix="mfa_models_") as folder:
            scratch = SysPath(folder).resolve()
            download = [self.mfa_python_exe.get_path(), "-m", "montreal_forced_aligner", "model", "download"]
            for model in (["acoustic", self.acoustic_model], ["dictionary", self.dictionary]):
                subprocess.check_call(download + model, cwd=scratch, env=_mfa_environment(scratch))

            models = SysPath(self.out_model_root.get_path()) / "pretrained_models"
            shutil.copytree(scratch / "mfa_root" / "pretrained_models", models, dirs_exist_ok=True)


class MergeWordAlignmentStoresJob(Job):
    """Merges the word alignment outputs from multiple shards into a final JSONL store."""

    def __init__(self, shards: List[tk.Path]):
        self.shards = shards
        self.out_store = self.output_path("word_alignments.jsonl.gz")
        self.out_num_seqs = self.output_var("num_seqs")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 4, "time": 2, "gpu": 0})

    def run(self):
        n = _merge_jsonl_gz(
            [p.get_path() for p in self.shards], self.out_store.get_path()
        )
        self.out_num_seqs.set(n)


def _store_jsonl_to_sqlite(jsonl_path: str, sqlite_path: str) -> int:
    """Stream a gzipped JSONL word-alignment store into a sqlite table, returns the row count."""
    import sqlite3

    conn = sqlite3.connect(sqlite_path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE alignments (seq_tag TEXT PRIMARY KEY, words TEXT NOT NULL)")
    n = 0
    batch: List[tuple] = []
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            batch.append((rec["seq_tag"], json.dumps(rec["words"])))
            n += 1
            if len(batch) >= 100_000:
                conn.executemany("INSERT INTO alignments VALUES (?, ?)", batch)
                batch = []
    if batch:
        conn.executemany("INSERT INTO alignments VALUES (?, ?)", batch)
    conn.commit()
    conn.close()
    return n


class ConvertWordAlignmentStoreToSqliteJob(Job):
    """Gzipped JSONL word-alignment store -> sqlite keyed by seq_tag, for per-seq lazy lookup.

    Loading the whole store into a python dict OOMs at Loquacious scale, so each worker queries the
    sqlite file read-only per seq_tag instead and memory stays flat.
    """

    def __init__(self, store: tk.Path):
        self.store = store
        self.rqmt = {"cpu": 1, "mem": 8, "time": 4}
        self.out_sqlite = self.output_path("word_alignments.sqlite")
        self.out_num_seqs = self.output_var("num_seqs")

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt)

    def run(self):
        n = _store_jsonl_to_sqlite(self.store.get_path(), self.out_sqlite.get_path())
        self.out_num_seqs.set(n)


def _add_returnn_to_path() -> None:
    """
    Makes the RETURNN of the settings importable in a job, and the recipes in the processes a dataset starts.
    """
    recipes = os.path.dirname(os.path.dirname(i6_experiments.__file__))
    sys.path[:0] = [recipes, get_returnn_root().get_path()]


def _store_records(jsonl_path: str) -> Iterator[Dict[str, Any]]:
    """
    :param jsonl_path: a gzipped JSONL word-alignment store
    :return: its records in order, one ``{"seq_tag": ..., "words": [[word, start, end], ...]}`` per sequence
    """
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _write_word_time_hdf(
    records: Iterable[Tuple[str, Sequence[Sequence[Any]]]], labels: List[str], hdf_path: str, *, sample_rate: int
) -> int:
    """
    :param records: per sequence its tag and its words, each a word of ``labels`` with its start and end in seconds
    :param labels: the words of the HDF
    :param hdf_path: the HDF to write, per word its start and end in samples and its index in ``labels``
    :param sample_rate: samples per second of the stored times, kept in the ``sample_rate`` attribute of the HDF
    :return: the number of sequences written
    """
    import h5py
    import numpy as np
    from returnn.datasets.hdf import SimpleHDFWriter

    index = {word: i for i, word in enumerate(labels)}
    writer = SimpleHDFWriter(filename=hdf_path, dim=len(labels), ndim=1, labels=labels)
    n = 0
    for seq_tag, words in records:
        values = []
        for word, start, end in words:
            times = [int(round(t * sample_rate)) for t in (start, end)]
            assert all(float(np.float32(v / sample_rate)) == t for v, t in zip(times, (start, end))), (seq_tag, word)
            values += times + [index[word]]
        data = np.asarray(values, dtype=np.int32)
        writer.insert_batch(data[None, :], seq_len={0: [int(data.shape[0])]}, seq_tag=[seq_tag])
        n += 1
    writer.close()
    with h5py.File(hdf_path, "r+") as f:
        f.attrs["sample_rate"] = sample_rate
    return n


def word_times_hdf_from_jsonl(jsonl_path: str, hdf_path: str, *, sample_rate: int) -> int:
    """
    Writes a word-alignment store as an HDF holding per word its start and end in samples and its label index.

    :param jsonl_path: the gzipped JSONL store, one ``{"seq_tag": ..., "words": [[word, start, end], ...]}`` per line
    :param hdf_path: the HDF to write, its labels are the sorted words of the store
    :param sample_rate: samples per second of the stored times, kept in the ``sample_rate`` attribute of the HDF
    :return: the number of sequences written
    """
    labels = sorted({word for rec in _store_records(jsonl_path) for word, _start, _end in rec["words"]})
    records = ((rec["seq_tag"], rec["words"]) for rec in _store_records(jsonl_path))
    return _write_word_time_hdf(records, labels, hdf_path, sample_rate=sample_rate)


def _letters(word: str) -> str:
    """
    :param word: a transcript or MFA word
    :return: its letters and digits in upper case, without its punctuation
    """
    return "".join(_WORD_PARTS.findall(word.upper()))


def _is_unk(word: str) -> bool:
    """
    :param word: an MFA word
    :return: whether it is the unknown word
    """
    return word.lower() == _UNK


def _group_fits(group: Sequence[str], word: str) -> bool:
    """
    :param group: consecutive MFA words
    :param word: a transcript word
    :return: whether the group spells the word, an ``<unk>`` standing for any letters
    """
    if not any(_is_unk(w) for w in group):
        return "".join(_letters(w) for w in group) == _letters(word)
    pattern = "".join(".+" if _is_unk(w) else re.escape(_letters(w)) for w in group)
    return re.fullmatch(pattern, _letters(word)) is not None


def transcript_word_groups(words: Sequence[str], mfa_words: Sequence[str]) -> List[Tuple[int, int]]:
    """
    Cuts the MFA words of an utterance into consecutive groups, one per transcript word.

    MFA keeps the order of the words, splits a word only at its punctuation and drops the punctuation, so a word takes
    at most one MFA word per part between its punctuation and a word of punctuation only takes none. A group fits its
    word when their letters spell it, case and punctuation aside, an ``<unk>`` standing for any letters.

    :param words: the transcript words
    :param mfa_words: the MFA words, ``<unk>`` the only marker
    :return: per transcript word the start and the end of its group in the MFA words
    :raises ValueError: when the MFA words cut into the transcript words in no way or in more than one
    """
    markers = sorted({w for w in mfa_words if w.startswith("<") and w.endswith(">") and not _is_unk(w)})
    if markers:
        raise ValueError(f"markers other than {_UNK}: {markers}")

    # per number of transcript words done, every count of MFA words they can take, with the number of ways (capped at
    # two) and the count before the last word
    reach: List[Dict[int, Tuple[int, int]]] = [{0: (1, 0)}]
    for word in words:
        most = len(_WORD_PARTS.findall(word))
        step: Dict[int, Tuple[int, int]] = {}
        for used, (ways, _before) in reach[-1].items():
            for end in range(used + min(1, most), min(used + most, len(mfa_words)) + 1):
                if _group_fits(mfa_words[used:end], word):
                    step[end] = (min(2, step.get(end, (0, 0))[0] + ways), used)
        reach.append(step)

    ways = reach[-1].get(len(mfa_words), (0, 0))[0]
    if ways != 1:
        raise ValueError(
            f"{len(mfa_words)} MFA words cut into {len(words)} transcript words in "
            f"{'no way' if ways == 0 else 'more than one way'}: {list(words)} {list(mfa_words)}"
        )
    groups: List[Tuple[int, int]] = []
    end = len(mfa_words)
    for done in range(len(words), 0, -1):
        start = reach[done][end][1]
        groups.append((start, end))
        end = start
    return groups[::-1]


def _match_kind(word: str, group: Sequence[str]) -> str:
    """
    :param word: a transcript word
    :param group: the MFA words that spell it
    :return: how they spell it
    """
    if not group:
        return "no MFA word, only punctuation"
    if len(group) > 1:
        if any(_is_unk(w) for w in group):
            return "split, <unk> for a part"
        return "split at an apostrophe or hyphen" if re.search("['\u2019-]", word) else "split at other punctuation"
    if _is_unk(group[0]):
        return "<unk> for the whole word"
    return "same word" if group[0].upper() == word.upper() else "same letters, other punctuation"


def _group_times(mfa_words: Sequence[Tuple[str, float, float]], start: int, end: int) -> Tuple[float, float]:
    """
    :param mfa_words: the MFA words of an utterance with their start and end in seconds
    :param start: the first MFA word of a transcript word
    :param end: the MFA word after its last one
    :return: the start and the end of the transcript word, one that takes no MFA word is at the end of the word before
    """
    if start < end:
        return mfa_words[start][1], mfa_words[end - 1][2]

    time = mfa_words[start - 1][2] if start > 0 else mfa_words[0][1]
    return time, time


def transcript_word_times_hdf(
    store_path: str,
    text_dict_path: str,
    hdf_path: str,
    summary_path: str,
    *,
    sample_rate: int,
    skip_mismatches: bool = False,
) -> int:
    """
    Writes the HDF of :func:`word_times_hdf_from_jsonl` with the words of the transcripts. A word runs from the start of
    the first MFA word that spells it to the end of the last (:func:`transcript_word_groups`).

    :param store_path: the gzipped JSONL MFA store
    :param text_dict_path: the transcript of every sequence by its tag, as ``CorpusToTextDictJob`` writes it
    :param hdf_path: the HDF to write, its labels are the sorted words of the transcripts
    :param summary_path: the summary of how the words matched
    :param sample_rate: samples per second of the stored times
    :param skip_mismatches: whether an utterance whose words do not match is left out, else it fails
    :return: the number of sequences written
    """
    texts = read_text_dict(text_dict_path)
    labels = sorted({word for text in texts.values() for word in text.split()})
    words_per_match: Counter = Counter()
    seqs_per_match: Counter = Counter()
    covered: Set[str] = set()
    mismatches: List[str] = []

    def records() -> Iterator[Tuple[str, List[Tuple[str, float, float]]]]:
        """
        :return: per sequence of the store its tag and its transcript words with their times
        """
        for rec in _store_records(store_path):
            seq_tag = rec["seq_tag"]
            words = texts[seq_tag].split()
            mfa = [(str(w), float(start), float(end)) for w, start, end in rec["words"]]
            covered.add(seq_tag)
            try:
                groups = transcript_word_groups(words, [w for w, _start, _end in mfa])
            except ValueError as exc:
                if skip_mismatches:
                    mismatches.append(f"{seq_tag}: {exc}")
                    continue
                raise ValueError(f"{seq_tag}: {exc}") from exc
            matches = [_match_kind(word, [w for w, _s, _e in mfa[a:b]]) for word, (a, b) in zip(words, groups)]
            words_per_match.update(matches)
            seqs_per_match.update(set(matches))
            yield seq_tag, [(word, *_group_times(mfa, a, b)) for word, (a, b) in zip(words, groups)]

    n = _write_word_time_hdf(records(), labels, hdf_path, sample_rate=sample_rate)
    missing = sorted(set(texts) - covered)
    lines = [
        f"sequences written {n}",
        f"transcripts without MFA words {len(missing)}: {missing[:10]}",
        f"transcript words {sum(words_per_match.values())}",
        f"words per match {dict(words_per_match)}",
        f"sequences per match {dict(seqs_per_match)}",
    ]
    if mismatches:
        lines += [f"left out for words that do not match {len(mismatches)}", *(f"  {m}" for m in mismatches[:10])]
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return n


class MfaWordStoreToWordTimeHdfJob(Job):
    """
    Converts a gzipped JSONL MFA word-alignment store into the word-time HDF of :func:`word_times_hdf_from_jsonl`.
    """

    def __init__(self, store: tk.Path, *, sample_rate: int):
        """
        :param store: the gzipped JSONL store
        :param sample_rate: samples per second of the stored times
        """
        self.store = store
        self.sample_rate = sample_rate
        self.rqmt = {"cpu": 1, "mem": 8, "time": 4}
        self.out_hdf = self.output_path("word_times.hdf")
        self.out_num_seqs = self.output_var("num_seqs")

    def tasks(self):
        """
        :return: the conversion task
        """
        yield Task("run", resume="run", rqmt=self.rqmt)

    def run(self):
        """
        Writes the HDF.
        """
        _add_returnn_to_path()
        self.out_num_seqs.set(
            word_times_hdf_from_jsonl(self.store.get_path(), self.out_hdf.get_path(), sample_rate=self.sample_rate)
        )


class MfaWordStoreToTranscriptWordTimeHdfJob(Job):
    """
    Writes the word-time HDF of :func:`transcript_word_times_hdf`, the words of the transcripts timed by MFA.
    """

    __sis_hash_exclude__ = {"skip_mismatches": False}

    def __init__(self, store: tk.Path, text_dict: tk.Path, *, sample_rate: int, skip_mismatches: bool = False):
        """
        :param store: the gzipped JSONL MFA store
        :param text_dict: the transcript of every sequence by its tag
        :param sample_rate: samples per second of the stored times
        :param skip_mismatches: whether an utterance whose words do not match is left out, else it fails
        """
        self.store = store
        self.text_dict = text_dict
        self.sample_rate = sample_rate
        self.skip_mismatches = skip_mismatches
        self.rqmt = {"cpu": 1, "mem": 8, "time": 4}
        self.out_hdf = self.output_path("word_times.hdf")
        self.out_summary = self.output_path("summary.txt")
        self.out_num_seqs = self.output_var("num_seqs")

    def tasks(self):
        """
        :return: the conversion task
        """
        yield Task("run", resume="run", rqmt=self.rqmt)

    def run(self):
        """
        Writes the HDF and the summary.
        """
        _add_returnn_to_path()
        self.out_num_seqs.set(
            transcript_word_times_hdf(
                self.store.get_path(),
                self.text_dict.get_path(),
                self.out_hdf.get_path(),
                self.out_summary.get_path(),
                sample_rate=self.sample_rate,
                skip_mismatches=self.skip_mismatches,
            )
        )


def word_time_hdf_seq_tags(hdf_path: str) -> List[str]:
    """
    :param hdf_path: the word-time HDF of :func:`word_times_hdf_from_jsonl`
    :return: the tags of the sequences it covers, in its order
    """
    import h5py

    with h5py.File(hdf_path, "r") as f:
        seq_tags = f["seqTags"]
        assert isinstance(seq_tags, h5py.Dataset), hdf_path
        return [tag.decode("utf-8") if isinstance(tag, bytes) else str(tag) for tag in seq_tags[...].tolist()]


class WordTimeHdfSeqTagsJob(Job):
    """
    Lists the sequences a word-time HDF covers, one tag per line, the segment file of a dataset that reads only them.
    """

    def __init__(self, hdf: tk.Path):
        """
        :param hdf: the word-time HDF
        """
        self.hdf = hdf
        self.out_seq_tags = self.output_path("seq_tags.txt")
        self.out_num_seqs = self.output_var("num_seqs")

    def tasks(self):
        """
        :return: the listing task
        """
        yield Task("run", mini_task=True)

    def run(self):
        """
        Writes the tags.
        """
        tags = word_time_hdf_seq_tags(self.hdf.get_path())
        with open(self.out_seq_tags.get_path(), "w", encoding="utf-8") as f:
            f.writelines(f"{tag}\n" for tag in tags)
        self.out_num_seqs.set(len(tags))


class MfaStoreToTextDictJob(Job):
    """MFA word-alignment store -> a TextDict (out.txt.gz, ``{seq_tag: 'words'}``) for sclite scoring.

    Joins each seq's aligned words (skipping ``<...>`` markers), lowercased, as the WER reference for
    the native-tokenizer arms.
    """

    def __init__(self, store: tk.Path, *, lowercase: bool = True):
        self.store = store
        self.lowercase = lowercase
        self.out_txt = self.output_path("out.txt.gz")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 4, "time": 2, "gpu": 0})

    def run(self):
        with gzip.open(self.store.get_path(), "rt", encoding="utf-8") as f_in, gzip.open(
            self.out_txt.get_path(), "wt", encoding="utf-8"
        ) as f_out:
            f_out.write("{\n")
            for line in f_in:
                rec = json.loads(line)
                words = [
                    w for (w, _b, _e) in rec["words"] if not (w.startswith("<") and w.endswith(">"))
                ]
                text = " ".join(words)
                if self.lowercase:
                    text = text.lower()
                f_out.write(f"{rec['seq_tag']!r}: {text!r},\n")
            f_out.write("}\n")


class _MfaAlignBase(Job):
    """Shared MFA forced-alignment job, parameterized over how the corpus is materialized.

    Subclasses implement ``_materialize`` to stage audio/text into scratch.
    """

    # an option at its default leaves the job id as it is
    __sis_hash_exclude__ = {"mfa_python_exe": None, "mfa_model_root": None, "aligner_options": None}

    def __init__(
        self,
        *,
        dictionary: str,
        acoustic_model: str,
        mfa_config_overrides: Optional[Dict[str, Any]],
        skip_missing: bool,
        debug: bool,
        mfa_python_exe: Optional[tk.Path],
        mfa_model_root: Optional[tk.Path],
        aligner_options: Optional[Dict[str, Any]],
    ):
        """
        :param dictionary: name of the pronunciation dictionary
        :param acoustic_model: name of the acoustic model
        :param mfa_config_overrides: MFA settings that replace the defaults
        :param skip_missing: whether utterances that MFA cannot align are listed in ``missing.txt``. If False, the job
            fails.
        :param debug: whether the temporary files are kept
        :param mfa_python_exe: path to the Python executable of the environment in which MFA is installed (see
            :func:`i6_experiments.users.sheremeta.alignment.mfa.container.get_mfa_python_exe`). If None, the job itself
            must run in the Apptainer image with MFA.
        :param mfa_model_root: folder with the acoustic model in ``pretrained_models/acoustic`` and the pronunciation
            dictionary in ``pretrained_models/dictionary`` (see :class:`DownloadMfaModelsJob`). If ``mfa_python_exe``
            is None, it must be None too, and the folder in the environment variable ``MFA_ROOT_DIR`` is used.
        :param aligner_options: arguments of MFA's ``PretrainedAligner``, for example its beams
        """
        assert (mfa_model_root is None) == (mfa_python_exe is None), "mfa_python_exe and mfa_model_root go together"

        self.dictionary = dictionary
        self.acoustic_model = acoustic_model
        self.mfa_config_overrides = {**_DEFAULT_MFA_OVERRIDES, **(mfa_config_overrides or {})}
        self.skip_missing = skip_missing
        self.debug = debug
        self.mfa_python_exe = mfa_python_exe
        self.mfa_model_root = mfa_model_root
        self.aligner_options = aligner_options

        self.out_alignments = self.output_path("word_alignments.jsonl.gz")
        self.out_missing = self.output_path("missing.txt")
        self.out_num_seqs = self.output_var("num_seqs")
        self.out_num_words = self.output_var("num_words")
        self.out_align_log = self.output_path("align.log")

    def tasks(self):
        # size the slurm request to mfa's own worker count so each mfa job gets a cpu and ~2g
        n = self.mfa_config_overrides["NUM_JOBS"]
        yield Task("run", rqmt={"cpu": n, "mem": n * 2, "time": 3, "gpu": 0})

    def _scratch_name(self) -> str:
        return "mfa"

    def _scratch_root(self) -> SysPath:
        canonical_root = SysPath(os.environ["MFA_ROOT_DIR"])
        slurm_id = os.environ.get("SLURM_JOB_ID", "local")
        # slurm id + pid keep this path unique so concurrent align jobs never share a root or postgres db
        return (
            canonical_root.parent
            / "s"
            / f"{self._scratch_name()}_{slurm_id}_{os.getpid()}"
        )

    def _mfa_root_shim(self) -> SysPath:
        # postgres rejects unix socket paths over ~107 bytes and mfa puts its socket under
        # MFA_ROOT_DIR (deep in hpcwork scratch), so mfa is handed a short node-local symlink instead
        return SysPath(tempfile.gettempdir()) / f"mfa_{os.getpid()}"

    def _setup_per_job_mfa_root(self, per_job_root: SysPath) -> dict:
        """Build an isolated writable MFA root for this job that symlinks the shared read-only models."""
        per_job_root.mkdir(parents=True, exist_ok=True)
        canonical_root = SysPath(os.environ["MFA_ROOT_DIR"])
        assert (canonical_root / "pretrained_models").exists(), (
            f"Canonical MFA root {canonical_root} has no pretrained_models; "
            f"EnsureMfaModelsJob should have populated it (check MFA_ROOT_DIR in worker_wrapper)."
        )
        for shared in (
            "pretrained_models",
            "extracted_models",
            "global_config.yaml",
            "command_history.yaml",
        ):
            src = canonical_root / shared
            if not src.exists():
                continue
            dst = per_job_root / shared
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(src)
        shim = self._mfa_root_shim()
        if shim.is_symlink() or shim.exists():
            shim.unlink()
        shim.symlink_to(per_job_root)
        env = os.environ.copy()
        env["MFA_ROOT_DIR"] = str(shim)
        return env

    def _setup_mfa_root_in_scratch(self, scratch: SysPath) -> Dict[str, str]:
        """
        Copies the acoustic model and the pronunciation dictionary to the temporary folder of the job, since the
        Apptainer container may not have access to ``mfa_model_root``.

        :param scratch: temporary folder of the job
        :return: environment variables for running MFA
        """
        assert self.mfa_model_root is not None
        models = SysPath(self.mfa_model_root.get_path()) / "pretrained_models"
        shutil.copytree(models, scratch / "mfa_root" / "pretrained_models")

        return _mfa_environment(scratch)

    def _materialize(self, corpus_dir: SysPath) -> Dict[str, str]:
        """Stage the dataset into ``corpus_dir`` and return the {audio_stem: seq_tag} mapping."""
        raise NotImplementedError

    def _run_helper(self, scratch: SysPath, env: Dict[str, str]) -> None:
        # all files for MFA are in scratch, since the Apptainer container may not have access to other folders
        python = _resolve_container_python() if self.mfa_python_exe is None else self.mfa_python_exe.get_path()
        alignments_path, missing_path = scratch / "word_alignments.jsonl.gz", scratch / "missing.txt"
        helper_cmd = [
            python,
            str(shutil.copy(_HELPER_SCRIPT, scratch)),
            "--corpus-dir",
            str(scratch / "corpus"),
            "--seq-tag-map",
            str(scratch / "seq_tag_map.json"),
            "--dictionary",
            self.dictionary,
            "--acoustic-model",
            self.acoustic_model,
            "--mfa-config",
            json.dumps(self.mfa_config_overrides, sort_keys=True),
            "--aligner-options",
            json.dumps(self.aligner_options or {}, sort_keys=True),
            "--out-alignments",
            str(alignments_path),
            "--out-missing",
            str(missing_path),
            "--out-counts",
            str(scratch / "counts.json"),
        ]
        if not self.skip_missing:
            helper_cmd.append("--no-skip-missing")
        with open(self.out_align_log.get_path(), "w", encoding="utf-8") as f:
            try:
                subprocess.check_call(helper_cmd, cwd=scratch, env=env, stdout=f, stderr=subprocess.STDOUT)
            finally:
                # the helper stops its postgres server unless it was killed, a leaked one holds the per-job root
                stop_cmd = [python, "-m", "montreal_forced_aligner", "server", "stop"]
                subprocess.run(stop_cmd, cwd=scratch, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
                for path, output in ((alignments_path, self.out_alignments), (missing_path, self.out_missing)):
                    if path.exists():
                        shutil.copyfile(path, output.get_path())

    def run(self):
        if self.mfa_python_exe is None:
            scratch = self._scratch_root()
            mfa_env = self._setup_per_job_mfa_root(scratch / "mfa_root")
        else:
            scratch = SysPath(tempfile.mkdtemp(prefix=f"{self._scratch_name()}_")).resolve()
            mfa_env = self._setup_mfa_root_in_scratch(scratch)
        # mfa's clean=True rmtree's MFA_ROOT_DIR/<corpus basename> on startup, so the staged corpus
        # must live next to the per-job mfa root, never inside it, else mfa wipes the corpus first
        corpus_dir = scratch / "corpus"

        # breadcrumb symlink so the scratch workspace is reachable from the job dir while running
        scratch_link = SysPath("mfa_scratch")
        if scratch_link.is_symlink():
            scratch_link.unlink()
        if not scratch_link.exists():
            scratch_link.symlink_to(scratch)

        try:
            print(f"materializing corpus into {corpus_dir} ...", flush=True)
            seq_tag_map = self._materialize(corpus_dir)
            print(f"materialized {len(seq_tag_map)} seqs, starting mfa (log: output/align.log)", flush=True)
            (scratch / "seq_tag_map.json").write_text(json.dumps(seq_tag_map))
            self._run_helper(scratch, mfa_env)
            counts = json.loads((scratch / "counts.json").read_text())
            self.out_num_seqs.set(counts["num_seqs"])
            self.out_num_words.set(counts["num_words"])
        finally:
            shim = self._mfa_root_shim()
            if shim.is_symlink():
                shim.unlink()
            if not self.debug:
                shutil.rmtree(scratch, ignore_errors=True)
                if scratch_link.is_symlink():
                    scratch_link.unlink()


def _align_shards(
    create_job: Callable[..., _MfaAlignBase],
    *,
    num_shards: int,
    max_concurrent: Optional[int],
    alias: Optional[str],
    output_alias: Optional[str],
) -> List[tk.Path]:
    """
    Creates one alignment job per shard.

    :param create_job: function that creates the alignment job of a shard from ``num_shards``, ``shard_index`` and
        ``after``, the output of an earlier alignment job that has to finish first
    :param num_shards: number of alignment jobs
    :param max_concurrent: number of alignment jobs that run at the same time. If None, all of them can run at the same
        time.
    :param alias: prefix for the names of the sisyphus aliases. If None, none are registered.
    :param output_alias: prefix for the names of the sisyphus outputs with the word alignments of every shard. If None,
        none are registered.
    :return: the word alignments of every shard
    """
    alignments: List[tk.Path] = []
    for index in range(num_shards):
        after = None
        if max_concurrent is not None and index >= max_concurrent:
            after = alignments[index - max_concurrent]
        job = create_job(num_shards=num_shards, shard_index=index, after=after)
        shard = f"shard_{index:04d}_of_{num_shards:04d}"
        if alias:
            job.add_alias(f"{alias}/{shard}")
        if output_alias:
            tk.register_output(f"{output_alias}/{shard}.jsonl.gz", job.out_alignments)
        alignments.append(job.out_alignments)

    return alignments


def _merge_shards(alignments: List[tk.Path], *, alias: Optional[str]) -> tk.Path:
    """
    :param alignments: the word alignments of every shard
    :param alias: prefix for the names of the sisyphus alias and outputs. If None, none are registered.
    :return: the word alignments of all shards in one file
    """
    merge = MergeWordAlignmentStoresJob(alignments)
    if alias:
        merge.add_alias(f"{alias}/merge")
        tk.register_output(f"{alias}/word_alignments.jsonl.gz", merge.out_store)
        tk.register_output(f"{alias}/num_seqs", merge.out_num_seqs)

    return merge.out_store
