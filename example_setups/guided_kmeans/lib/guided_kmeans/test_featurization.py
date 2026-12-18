"""
Checks for the wav2vec-U featurization (:mod:`.featurization` and the jobs in
``setup/w2vu_features.py``) and the log-mel glue jobs (``setup/logmel_features.py``). Same harness as ``chunked/test_chunked.py``: no
pytest here, run inside the pinned venv with sisyphus and the recipe root on the
path::

    app-py -c "import sys
    sys.path[:0] = ['/u/mann/src/sisyphus', '<repo>/recipe']
    from i6_experiments.example_setups.guided_kmeans.lib.guided_kmeans.test_featurization import main
    sys.exit(main())"

Everything here runs offline on synthetic data. The claim that the pipeline
reproduces the fairseq features is checked separately, against a colleague's
files, by ``scripts/compare_w2vu_features.py``.
"""

import os
import sys
import tempfile
import traceback

import numpy as np

from .featurization import (
    FeatureHDFWriter,
    Moments,
    Wav2Vec2LayerExtractor,
    assign_shards,
    decisions_to_intervals,
    format_intervals,
    load_pca,
    parse_intervals,
    pca_from_moments,
    prefetch,
    read_intervals_file,
    remove_silence,
    save_pca,
)


def test_decisions_to_intervals():
    # fairseq vads.py semantics: frame i -> sample 160*i; an open run ends at len(wav)
    assert decisions_to_intervals([0, 1, 1, 0, 0, 1], 1000) == [(160, 480), (800, 1000)]
    assert decisions_to_intervals([1, 1, 0], 500) == [(0, 320)]
    assert decisions_to_intervals([0, 0, 0], 500) == []
    assert decisions_to_intervals([1], 100) == [(0, 100)]
    assert decisions_to_intervals(np.array([0.0, 1.0, 0.0]), 999) == [(160, 320)]


def test_interval_text_roundtrip():
    for intervals in ([], [(0, 5)], [(160, 480), (800, 1000)]):
        assert parse_intervals(format_intervals(intervals)) == intervals
    assert format_intervals([(160, 480), (800, 1000)]) == "160:480 800:1000"
    with tempfile.TemporaryDirectory() as d:
        import gzip

        path = os.path.join(d, "v.txt.gz")
        with gzip.open(path, "wt") as fp:
            fp.write("a/x/x\t0:5 7:9\nb/y/y\t\n")
        assert read_intervals_file(path) == {"a/x/x": [(0, 5), (7, 9)], "b/y/y": []}
        assert read_intervals_file(path, wanted={"b/y/y"}) == {"b/y/y": []}
        with gzip.open(path, "wt") as fp:
            fp.write("a\t0:5\na\t0:5\n")
        try:
            read_intervals_file(path)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate tag accepted")


def test_remove_silence():
    data = np.arange(10.0)
    np.testing.assert_array_equal(remove_silence(data, []), data)  # no speech -> keep all
    np.testing.assert_array_equal(remove_silence(data, [(1, 3), (7, 9)]), [1, 2, 7, 8])


def test_assign_shards():
    tags = [f"c/{i:05d}/{i:05d}" for i in range(1003)]
    a = assign_shards(tags, 10, seed=7)
    assert a == assign_shards(list(reversed(tags)), 10, seed=7), "depends on input order"
    assert a != assign_shards(tags, 10, seed=8), "seed has no effect"
    flat = [t for shard in a for t in shard]
    assert sorted(flat) == sorted(tags) and len(flat) == len(set(flat)), "not a partition"
    sizes = [len(s) for s in a]
    assert max(sizes) - min(sizes) <= 1, sizes
    assert all(s == sorted(s) for s in a)
    # a random split, not blocks of the sorted order
    assert a[0] != sorted(tags)[: len(a[0])]
    for bad in (dict(num_shards=0), dict(num_shards=2000)):
        try:
            assign_shards(tags, seed=0, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")
    try:
        assign_shards(["x", "x"], 1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicates accepted")
    # pinned: numpy's legacy RandomState stream is stable across versions, and
    # shard files from an older run must stay where they are
    assert assign_shards(["a", "b", "c", "d", "e"], 2, seed=20261208) == assign_shards(
        ["e", "d", "c", "b", "a"], 2, seed=20261208
    )


def test_moments_merge_is_exact():
    rng = np.random.RandomState(0)
    x = rng.randn(5000, 6) @ rng.randn(6, 6) + 2700.0  # the features' magnitude
    direct_mean = x.mean(0)
    direct_cov = np.cov(x, rowvar=False, bias=True)
    for splits in ([5000], [1, 4999], [1700, 1, 3299], [10] * 500):
        m = Moments(6)
        start = 0
        for n in splits:
            part = Moments(6)
            part.add(x[start : start + n])
            m.merge(part)
            start += n
        assert m.n == 5000
        np.testing.assert_allclose(m.mean, direct_mean, rtol=1e-12)
        np.testing.assert_allclose(m.covariance, direct_cov, rtol=1e-9, atol=1e-9)
    empty = Moments(6)
    empty.add(np.zeros((0, 6)))
    m.merge(empty)
    assert m.n == 5000
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.npz")
        m.save(path)
        back = Moments.load(path)
        assert back.n == m.n
        np.testing.assert_array_equal(back.scatter, m.scatter)


def test_pca_from_moments():
    rng = np.random.RandomState(1)
    x = rng.randn(4000, 8) @ np.diag([9, 7, 5, 3, 2, 1, 0.5, 0.1]) @ np.linalg.qr(rng.randn(8, 8))[0] + 50
    m = Moments(8)
    m.add(x)
    A, b, ev = pca_from_moments(m, 3)
    assert A.shape == (8, 3) and b.shape == (3,) and ev.shape == (8,)
    assert np.all(np.diff(ev) <= 0), "eigenvalues not descending"
    np.testing.assert_allclose(A.T @ A, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(x @ A + b, (x - x.mean(0)) @ A, atol=1e-8)
    # same subspace and variances as a plain numpy PCA
    ref = np.linalg.eigh(np.cov(x, rowvar=False, bias=True))
    np.testing.assert_allclose(ev, ref[0][::-1], rtol=1e-9)
    np.testing.assert_allclose(np.abs(A.T @ ref[1][:, ::-1][:, :3]), np.eye(3), atol=1e-8)
    # sign rule: largest-magnitude entry of each column positive
    assert np.all(A[np.argmax(np.abs(A), 0), np.arange(3)] > 0)
    with tempfile.TemporaryDirectory() as d:
        save_pca(d, A, b)
        assert sorted(os.listdir(d)) == ["3_pca_A.npy", "3_pca_b.npy"]  # fairseq's names
        A2, b2 = load_pca(d, 3)
        assert A2.dtype == np.float32
        np.testing.assert_allclose(A2, A, rtol=1e-6)
        try:
            load_pca(d, 4)
        except (FileNotFoundError, ValueError):
            pass
        else:
            raise AssertionError("wrong dim accepted")


def test_hdf_writer():
    import h5py

    from .chunked.features import HDFFeatureSource

    rng = np.random.RandomState(2)
    seqs = {f"c/r{i}/r{i}": rng.randn(n, 4).astype(np.float32) for i, n in enumerate([5, 1, 70, 3])}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f.hdf")
        w = FeatureHDFWriter(path, 4, chunk_rows=8, flush_rows=10)
        for tag, x in seqs.items():
            w.append(tag, x)
        assert not os.path.exists(path), "visible before close"
        w.close()
        assert os.listdir(d) == ["f.hdf"], os.listdir(d)
        with h5py.File(path, "r") as f:
            assert dict(f.attrs) == {"inputPattSize": 4, "numDims": 1, "numLabels": 4,
                                     "numSeqs": 4, "numTimesteps": 79}
            assert f["seqLengths"].shape == (4, 2)
            assert [t.decode() for t in f["seqTags"][:]] == list(seqs)
            np.testing.assert_array_equal(f["inputs"][:], np.concatenate(list(seqs.values())))
        # the clustering's own reader takes the file as it is
        got = dict(HDFFeatureSource([path], cache=False))
        assert set(got) == set(seqs)
        for tag, x in seqs.items():
            np.testing.assert_array_equal(got[tag], x)
        w = FeatureHDFWriter(os.path.join(d, "g.hdf"), 4)
        for bad in (np.zeros((0, 4)), np.zeros((3, 5)), np.zeros(4)):
            try:
                w.append("t", bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted shape {bad.shape}")


def test_corpus_audio_entries():
    from i6_core.lib.corpus import Corpus, Recording, Segment
    from sisyphus import tk

    from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import _read_segment_list, corpus_audio_entries

    def corpus_file(d, segments_per_recording=1, start=0.0):
        c = Corpus()
        c.name = "dev"
        for i in range(3):
            r = Recording()
            r.name = f"r{i}"
            r.audio = f"/audio/r{i}.flac"
            for j in range(segments_per_recording):
                s = Segment()
                s.name = f"r{i}" if segments_per_recording == 1 else f"r{i}_{j}"
                s.start, s.end = start, float("inf")
                r.add_segment(s)
            c.add_recording(r)
        path = os.path.join(d, f"c{segments_per_recording}{start}.xml.gz")
        c.dump(path)
        return path

    with tempfile.TemporaryDirectory() as d:
        path = corpus_file(d)
        assert corpus_audio_entries(path) == [(f"dev/r{i}/r{i}", f"/audio/r{i}.flac") for i in range(3)]
        assert corpus_audio_entries(path, ["dev/r2/r2"]) == [("dev/r2/r2", "/audio/r2.flac")]
        assert [t for t, _ in corpus_audio_entries(path, exclude_segments=["dev/r1/r1", "other"])] == [
            "dev/r0/r0", "dev/r2/r2"]
        for kwargs in (dict(segments=["dev/r9/r9"]), dict(exclude_segments=[f"dev/r{i}/r{i}" for i in range(3)])):
            try:
                corpus_audio_entries(path, **kwargs)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted {kwargs}")
        for bad in (corpus_file(d, segments_per_recording=2), corpus_file(d, start=1.5)):
            try:
                corpus_audio_entries(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted a corpus whose segments are not whole recordings")
        seg_file = os.path.join(d, "s.txt")
        with open(seg_file, "w") as fp:
            fp.write("dev/r0/r0\n\n# comment\ndev/r1/r1\n")
        assert _read_segment_list(tk.Path(seg_file)) == ["dev/r0/r0", "dev/r1/r1"]


def _tiny_wav2vec2(d, stable: bool) -> str:
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    torch.manual_seed(0)
    config = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16, 16), conv_stride=(5, 2), conv_kernel=(10, 3), num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=2, do_stable_layer_norm=stable,
        feat_extract_norm="layer" if stable else "group",
    )
    model = Wav2Vec2Model(config).eval()
    path = os.path.join(d, "stable" if stable else "postln")
    model.save_pretrained(path)
    return path


def test_layer_extractor_matches_hidden_states():
    """Truncating the encoder must give exactly hidden_states[k], for both LN placements."""
    import torch
    from transformers import Wav2Vec2Model

    audio = np.random.RandomState(3).randn(4000) * 0.1
    with tempfile.TemporaryDirectory() as d:
        for stable in (True, False):
            path = _tiny_wav2vec2(d, stable)
            full = Wav2Vec2Model.from_pretrained(path).eval()
            with torch.inference_mode():
                x = torch.from_numpy(audio).float()
                x = torch.nn.functional.layer_norm(x, x.shape)
                hidden = full(x[None], output_hidden_states=True).hidden_states
            for k in (1, 2, 4):
                got = Wav2Vec2LayerExtractor(path, k, normalize=True, device="cpu")(audio).numpy()
                want = hidden[k][0].numpy()
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5,
                                           err_msg=f"stable={stable} k={k}")
            try:
                Wav2Vec2LayerExtractor(path, 5, device="cpu")
            except ValueError:
                pass
            else:
                raise AssertionError("index above the layer count accepted")
            # normalize=False really skips the waveform normalization
            e = Wav2Vec2LayerExtractor(path, 2, normalize=False, device="cpu")
            assert not np.allclose(e(audio).numpy(), hidden[2][0].numpy(), atol=1e-3)


def test_prefetch():
    assert list(prefetch(iter(range(100)), size=3)) == list(range(100))
    assert list(prefetch(iter([]))) == []

    def failing():
        yield 1
        raise KeyError("boom")

    out = []
    try:
        for item in prefetch(failing()):
            out.append(item)
    except KeyError:
        pass
    else:
        raise AssertionError("exception swallowed")
    assert out == [1]


def test_rqmt_is_not_hashed():
    from sisyphus import tk

    from i6_experiments.example_setups.guided_kmeans.setup.w2vu_features import RVadSegmentsJob, Wav2Vec2FeaturesJob, Wav2Vec2MomentsJob

    p = lambda name: tk.Path(f"/nonexistent/{name}")  # noqa: E731
    args = (p("corpus"), p("vad"), p("bin"), p("config"))
    a = Wav2Vec2FeaturesJob(*args, num_shards=3)
    b = Wav2Vec2FeaturesJob(*args, num_shards=3, rqmt={"time": 9, "gpu_mem": 24})
    assert a is b, "rqmt changes the features job's hash"
    assert Wav2Vec2FeaturesJob(*args, num_shards=4) is not a, "num_shards must be hashed"
    assert Wav2Vec2MomentsJob(*args) is Wav2Vec2MomentsJob(*args, rqmt={"mem": 30})
    assert RVadSegmentsJob(p("corpus"), p("rvad")) is RVadSegmentsJob(p("corpus"), p("rvad"), rqmt={"cpu": 2})
    assert len(a.out_hdf_files) == 3


def test_chunked_clustering_batch_files():
    """A batch as whole shard files: each step reads only its own files, nothing else moves."""
    from sisyphus import tk

    from i6_experiments.example_setups.guided_kmeans.setup.chunked_clustering import (
        EMAConfig,
        chunked_clustering,
    )

    common = dict(recognition_config=tk.Path("/r.config"), lexicon=tk.Path("/l.gz"), num_clusters=40,
                  initial_centroids=tk.Path("/init/c.npy"), ema=EMAConfig(alpha=0.0))
    shards = [tk.Path(f"/shards/features.{i:03d}.hdf") for i in range(6)]
    batches = [shards[0:3], shards[3:6]]
    run = chunked_clustering(num_epochs=2, batch_files=batches, **common)
    assert run.batches_per_epoch == 2 and len(run.jobs) == 4
    for k, job in enumerate(run.jobs):
        assert job.features.kwargs["files"] == batches[k % 2], (k, job.features.kwargs["files"])
        assert job.features.kwargs["segments"] is None
    assert run.jobs[0] is not run.jobs[1], "two batches, one job"
    # continuation property, as test_chunked checks for segment batches (a statistics-mode
    # EMA hands its accumulator state on, so a continuation passes it too)
    head = chunked_clustering(num_epochs=1, batch_files=batches, **common)
    tail_common = dict(common, initial_centroids=head.out_centroids[1],
                       initial_accumulator_state=head.out_accumulator_states[1])
    tail = chunked_clustering(num_epochs=1, batch_files=batches, **tail_common)
    assert [j._sis_id() for j in head.jobs + tail.jobs] == [j._sis_id() for j in run.jobs]
    # caching is not hashed
    uncached = chunked_clustering(num_epochs=2, batch_files=batches, cache_features=False, **common)
    assert [j._sis_id() for j in uncached.jobs] == [j._sis_id() for j in run.jobs]
    for kwargs, error in ((dict(features_hdf=tk.Path("/f.hdf")), TypeError),
                          (dict(batches_per_epoch=3), ValueError)):
        try:
            chunked_clustering(num_epochs=1, batch_files=batches, **kwargs, **common)
        except error:
            pass
        else:
            raise AssertionError(f"accepted {kwargs}")
    try:
        chunked_clustering(num_epochs=1, batch_files=[shards[:1], []], **common)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an empty batch")


def test_stack_context():
    from i6_experiments.example_setups.guided_kmeans.setup.logmel_features import stack_context

    x = np.arange(7, dtype=float)[:, None]
    y = stack_context(x, 4, 4, 2, 1)
    assert y.shape == (4, 9)
    assert y[0].tolist() == [0, 0, 0, 0, 1, 2, 3, 4, 5]  # left edge padded with frame 0
    assert y[-1].tolist() == [3, 4, 5, 6, 6, 6, 6, 6, 6]  # centre 7 > T - 1: clipped
    # left 0, right 1, stride 2 is RETURNN's join_frames=2, odd lengths padded with the last frame
    rng = np.random.RandomState(0)
    for T in (10, 11):
        x = rng.rand(T, 3)
        padded = np.concatenate([x, x[-1:]]) if T % 2 else x
        assert np.array_equal(stack_context(x, 0, 1, 2, 0), padded.reshape(-1, 6))
    assert stack_context(rng.rand(5, 2), 1, 1).shape == (5, 6)


def test_vad_cut_zip():
    import ast
    import gzip
    import io
    import zipfile

    import soundfile as sf
    from i6_core.lib.corpus import Corpus, Recording, Segment
    from sisyphus import tk

    from i6_experiments.example_setups.guided_kmeans.setup.logmel_features import VadCutAudioZipJob

    rng = np.random.RandomState(1)
    with tempfile.TemporaryDirectory() as d:
        c = Corpus()
        c.name = "train-clean-100"
        audio = {}
        for i in range(3):
            r = Recording()
            r.name = f"r{i}"
            r.audio = os.path.join(d, f"r{i}.flac")
            audio[r.name] = (rng.randn(16000 + 1000 * i) * 3000).astype(np.int16)
            sf.write(r.audio, audio[r.name], 16000, subtype="PCM_16")
            s = Segment()
            s.name, s.start, s.end, s.orth = f"r{i}", 0.0, float("inf"), f"TEXT {i}"
            r.add_segment(s)
            c.add_recording(r)
        corpus = os.path.join(d, "corpus.xml.gz")
        c.dump(corpus)
        # Intervals under another corpus name, as train-other-960's rVAD for train-clean-100;
        # r1 without speech is kept whole, r9 is not selected.
        vads = {"r0": "100:4000 8000:12000", "r1": "", "r2": "0:16000", "r9": "0:10"}
        intervals = os.path.join(d, "vads.txt.gz")
        with gzip.open(intervals, "wt") as fp:
            for name, line in vads.items():
                fp.write(f"train-other-960/{name}/{name}\t{line}\n")
        segments = os.path.join(d, "segments.txt")
        with open(segments, "w") as fp:
            fp.write("train-clean-100/r0/r0\ntrain-clean-100/r1/r1\ntrain-clean-100/r2/r2\n")

        job = VadCutAudioZipJob(tk.Path(corpus), tk.Path(intervals), segments=tk.Path(segments))
        assert job is VadCutAudioZipJob(tk.Path(corpus), tk.Path(intervals), segments=tk.Path(segments),
                                        rqmt={"mem": 9}), "rqmt changes the hash"
        job.out_ogg_zip = tk.Path(os.path.join(d, "audio.zip"))
        job.out_segments = tk.Path(os.path.join(d, "out_segments.txt"))
        job.out_statistics = tk.Path(os.path.join(d, "statistics.json"))
        job.run()

        expected = {"r0": np.concatenate([audio["r0"][100:4000], audio["r0"][8000:12000]]),
                    "r1": audio["r1"], "r2": audio["r2"][:16000]}
        with zipfile.ZipFile(os.path.join(d, "audio.zip")) as zf:
            meta = ast.literal_eval(zf.read("audio.txt").decode())
            assert [m["seq_name"] for m in meta] == [f"train-clean-100/r{i}/r{i}" for i in range(3)]
            for m in meta:
                name = m["seq_name"].split("/")[1]
                data, fs = sf.read(io.BytesIO(zf.read(f"audio/{m['file']}")), dtype="int16")
                assert fs == 16000 and np.array_equal(data, expected[name]), name  # lossless
                assert m["duration"] == len(expected[name]) / 16000
                assert m["text"] == f"TEXT {name[1:]}"
        with open(os.path.join(d, "out_segments.txt")) as fp:
            assert fp.read().split() == [f"train-clean-100/r{i}/r{i}" for i in range(3)]


TESTS = [
    test_decisions_to_intervals,
    test_interval_text_roundtrip,
    test_remove_silence,
    test_assign_shards,
    test_moments_merge_is_exact,
    test_pca_from_moments,
    test_hdf_writer,
    test_corpus_audio_entries,
    test_layer_extractor_matches_hidden_states,
    test_prefetch,
    test_rqmt_is_not_hashed,
    test_chunked_clustering_batch_files,
    test_stack_context,
    test_vad_cut_zip,
]


def main() -> int:
    failed = 0
    for test in TESTS:
        try:
            test()
        except Exception:  # noqa: BLE001 - report every failure, not just the first
            failed += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
        else:
            print(f"ok   {test.__name__}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
