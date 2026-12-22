"""
Per-frame reference labels for features stored in many shards, without copying the features.

:class:`.vq_baseline.SegmentedFeaturesFromAlignmentJob` writes labels together with a copy of
the features; for the 120 shards of 960 h that copy would be ~350 GB. This job writes only the
labels, keyed by the features' own tags, for
:class:`..lib.guided_kmeans.chunked.reference_labels.ReferenceLabelRecognizer`, and the list of
sequences that have labels, as ``segments`` for the epochs (a sequence without labels would stop
the recognizer).
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from typing import Sequence

import numpy as np

from sisyphus import Job, Task, tk

from .vq_baseline import _load_alignment, _read_hdf_index, _strip_corpus_prefix


class ShardReferenceLabelsJob(Job):
    """
    ``{feature tag: [T] uint8}`` for every sequence of ``features`` that the alignment covers.

    Tags are matched without their corpus prefix (as in ``SegmentedFeaturesFromAlignmentJob``);
    lengths must agree exactly. Label indices are kept as they are: the setup's lexicon order
    with silence at 0, the model's column order.

    :param features: the feature HDFs (e.g. ``w2vu_features(...).out_hdf_files``)
    :param alignment: per-frame labels, ``.pkl`` or RETURNN ``.hdf`` shards (see
        ``vq_baseline._load_alignment``)
    """

    def __init__(self, features: Sequence[tk.Path], alignment: Sequence[tk.Path]):
        self.features = list(features)
        self.alignment = list(alignment)
        self.out_labels = self.output_path("labels.pkl")
        self.out_segments = self.output_path("segments")
        self.out_summary = self.output_path("summary.json")

    def tasks(self):
        yield Task("run", rqmt={"cpu": 1, "mem": 12, "time": 2})

    def run(self):
        indices = [_read_hdf_index(path.get_path())[:2] for path in self.features]
        wanted = {_strip_corpus_prefix(tag) for tags, _ in indices for tag in tags}
        alignment = _load_alignment(self.alignment, wanted=wanted)

        labels, segments, missing = {}, [], []
        frames, histogram = 0, Counter()
        for tags, lengths in indices:
            for tag, length in zip(tags, lengths):
                ref = alignment.get(_strip_corpus_prefix(tag))
                if ref is None:
                    missing.append(tag)
                    continue
                if len(ref) != length:
                    raise ValueError(f"{tag}: {len(ref)} alignment frames for {length} feature frames")
                if len(ref) and (ref.min() < 0 or ref.max() > 255):
                    raise ValueError(f"{tag}: labels outside [0, 255]")
                labels[tag] = ref.astype(np.uint8)
                segments.append(tag)
                frames += int(length)
                histogram.update(dict(enumerate(np.bincount(ref).tolist())))

        with open(self.out_labels.get_path(), "wb") as f:
            pickle.dump(labels, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(self.out_segments.get_path(), "w") as f:
            f.write("".join(f"{tag}\n" for tag in segments))
        total = sum(len(tags) for tags, _ in indices)
        summary = {
            "sequences": total,
            "with_labels": len(segments),
            "without_labels": len(missing),
            "frames_with_labels": frames,
            "label_frames": {int(k): int(v) for k, v in sorted(histogram.items())},
            "examples_without_labels": missing[:20],
        }
        with open(self.out_summary.get_path(), "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps({k: v for k, v in summary.items() if k != "label_frames"}, indent=2))
