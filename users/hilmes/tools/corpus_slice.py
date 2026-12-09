"""
Random slice of an ogg-zip corpus by audio duration, as a segment list (for forwarding a subset of a training corpus).
"""
import ast
import random
import zipfile
from typing import Optional

from sisyphus import tk, Job, Task

# recipe imports at module level: inside run() the cwd is the job dir
from i6_core.lib import corpus


class SampleCorpusSegmentsJob(Job):
    """
    Draws whole segments of an ogg zip in random order until `hours` of audio are collected and writes their
    seq names. restrict_bliss: only segments whose "<recording>/<segment>" part is in this bliss corpus
    (e.g. the train-other-500 part of the merged train-other-960 zip). Durations come from the zip metadata
    (LibriSpeech bliss segments have end = inf).
    """

    def __init__(self, ogg_zip: tk.Path, hours: float, seed: int = 0, restrict_bliss: Optional[tk.Path] = None):
        self.ogg_zip = ogg_zip
        self.hours = hours
        self.seed = seed
        self.restrict_bliss = restrict_bliss

        self.out_segments = self.output_path("segments")
        self.out_hours = self.output_var("hours")
        self.out_num_segments = self.output_var("num_segments")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 8, "time": 1})

    def run(self):
        with zipfile.ZipFile(self.ogg_zip.get_path()) as z:
            txt = [n for n in z.namelist() if n.endswith(".txt")]
            assert len(txt) == 1, txt
            meta = ast.literal_eval(z.read(txt[0]).decode("utf8"))
        segs = sorted((m["seq_name"], float(m["duration"])) for m in meta)
        if self.restrict_bliss is not None:
            c = corpus.Corpus()
            c.load(self.restrict_bliss.get_path())
            keep = {s.fullname().split("/", 1)[1] for s in c.segments()}
            segs = [(n, d) for n, d in segs if n.split("/", 1)[1] in keep]
            assert len(segs) == len(keep), f"{len(keep)} restrict segments, {len(segs)} found in the zip"
        random.Random(self.seed).shuffle(segs)
        target, total, chosen = self.hours * 3600.0, 0.0, []
        for name, dur in segs:
            if total >= target:
                break
            chosen.append(name)
            total += dur
        with open(self.out_segments.get_path(), "wt") as f:
            f.write("\n".join(sorted(chosen)) + "\n")
        self.out_hours.set(total / 3600.0)
        self.out_num_segments.set(len(chosen))
