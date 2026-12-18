import getpass

from sisyphus import tk

_ASR3_ROOT = "/work/asr3/michel/mann/"
_ASR4_ROOT = "/work/asr4/mann/"


def moved_from_asr3(path: str) -> tk.Path:
    """
    Path to a tool that was copied 1:1 from /work/asr3/michel/mann to /work/asr4/mann
    (2026-09-17). It is hashed as its old asr3 location, so every job computed before
    the move keeps its hash. Only use this for byte-identical copies: a rebuilt tool
    under the same path would not trigger any recomputation.
    """
    assert path.startswith(_ASR4_ROOT), f"not an asr4 path: {path}"
    return tk.Path(path, hash_overwrite=_ASR3_ROOT + path[len(_ASR4_ROOT):])


# Change these path such that they match your environment
cur_user = getpass.getuser()

if cur_user == "lkleppel":
    RETURNN_PYTHON_EXE = tk.Path("/usr/bin/python3")
    RETURNN_ROOT = tk.Path("/u/mann/src/returnn")

    RASR_PATH = tk.Path("/work/asr4/lkleppel/rasr_dev/ngram_linear_search/rasr/arch/linux-x86_64-standard")    # for linear search
    RASR_PATH_FORWARD_BACKWARD = tk.Path("/work/asr4/lkleppel/rasr_dev/forward-backward/rasr/arch/linux-x86_64-standard")    # for forward-backward
    # Same search, storing only states that survive pruning (~constant memory per frame),
    # double-precision alpha/beta, and the optional sentence-end score. A separate path
    # because the RASR path is hashed: switching the one above would recompute every run.
    RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT = tk.Path("/work/asr4/lkleppel/rasr_dev/forward-backward/rasr_mem_efficient/arch/linux-x86_64-standard")
    # Linear search with the `num-hmm-states` parameter (left-to-right states per phoneme,
    # tied emissions). At one state it searches exactly like RASR_PATH.
    RASR_PATH_HMM_STATES = tk.Path("/work/asr4/lkleppel/rasr_dev/ngram_linear_search/rasr_hmm_states/arch/linux-x86_64-standard")
    # The memory-efficient forward-backward search with the same `num-hmm-states` /
    # `tie-hmm-states` parameters. At one tied state it computes exactly like
    # RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT.
    RASR_PATH_FORWARD_BACKWARD_HMM_STATES = tk.Path("/work/asr4/lkleppel/rasr_dev/forward-backward/rasr_hmm_states/arch/linux-x86_64-standard")
    # The linear search of RASR_PATH_HMM_STATES with general left-to-right topologies
    # (`phoneme-topology` / `silence-topology`, 2026-12-07). Without them it searches exactly
    # like RASR_PATH_HMM_STATES. A separate copy so that rebuilding it cannot hit running decodes.
    RASR_PATH_TOPOLOGY = tk.Path("/work/asr4/lkleppel/rasr_dev/ngram_linear_search/rasr_topology/arch/linux-x86_64-standard")
else:
    RETURNN_PYTHON_EXE = moved_from_asr3("/work/asr4/mann/virtualenv/2025-04-23_tensorflow-2.17_onnx-1.20_v1/bin/python3.11")
    RETURNN_ROOT = tk.Path("/u/mann/src/returnn")

    RASR_PATH = moved_from_asr3("/work/asr4/mann/tools/rasr/librasr_recog2/arch/linux-x86_64-standard")
    # Local forward-backward build. lkleppel's build cannot be used from this setup:
    # it is compiled in the Ubuntu-24.04 image and ships librasr.cpython-312-*.so,
    # which RETURNN_PYTHON_EXE (3.11) does not even recognize as a module, so the FB
    # worker pool dies with "ModuleNotFoundError: No module named 'librasr'".
    # This build is the same source compiled against python 3.11 (MODULE_CUDA=OFF,
    # MODULE_TENSORFLOW=OFF); see build_with_python.sh next to it.
    RASR_PATH_FORWARD_BACKWARD = moved_from_asr3("/work/asr4/mann/tools/rasr/fwd_bwd/arch/linux-x86_64-standard")
    # No python-3.11 build of the memory-efficient forward-backward search exists yet.
    RASR_PATH_FORWARD_BACKWARD_MEM_EFFICIENT = None
    # The linear search with HMM states is RASR_PATH itself: librasr_recog2 was pulled
    # to lkleppel's 17d7d9f7 ("arbitrary number of HMM states") and rebuilt in place
    # on 2026-10-29. At one state it searches as before, and num-hmm-states only
    # reaches a config above 1, so every existing decode keeps its hash.
    # 2026-12-09: fast-forwarded to her 329a34e8 (origin/linear-search: ac83ba56
    # "num-silence-hmm-states", 329a34e8 general right-to-left topologies), built
    # beside it in librasr_recog2_next and swapped in file by file (old binaries in
    # librasr_recog2_backup_17d7d9f7). Re-running three finished decodes with it gave
    # identical hypotheses: 1 state (2,786 cv utts), 2 and 3 states with simulated
    # silence. One change is not neutral: with tie-hmm-states=false the score layout
    # gives silence num-silence-hmm-states (default 1) columns instead of
    # num-hmm-states, so an *untied* S>1 model (gmm_weights/untied_states) no longer matches
    # and fails RASR's dimension check - finished decodes are unaffected.
    RASR_PATH_HMM_STATES = RASR_PATH
    # No python-3.11 build of the forward-backward search with HMM states exists yet.
    RASR_PATH_FORWARD_BACKWARD_HMM_STATES = None
    RASR_PATH_TOPOLOGY = None


#: The backoff n-gram HMM forward-backward CUDA op (see its SPEC.md and README).
#: Not per-user: it lives under /work/asr4, which every job container binds, and
#: it is read-only to everyone but its owner. /u/mann would *not* work -- the
#: binds in settings.py:worker_wrapper do not include it.
#:
#: Hashed like the RASR paths are, so pointing at a different checkout is a
#: different tool and recomputes. Rebuilding in place does not, which is the
#: same bargain RASR_PATH makes.
BACKOFF_FB = tk.Path("/work/asr4/mann/tools/backoff_fb")
#: The same source (copied 2026-11-10 from the checkout above, whose release build dates
#: from 10-18, after its last source change), built in lkleppel's job image (python
#: 3.12 / torch 2.12 / CUDA 13.2; mann's _ext is a cpython-311 module). CUDA 13 no
#: longer targets sm_61/sm_70, so it covers sm_75 to sm_89 only: no GTX 1080 (gpu_11gb),
#: no V100 (gpu_32gb). Its test suite passes on an L40S as mann's does (886 passed, 9
#: skipped). Unused so far: lkleppel's GPU epochs run in mann's image with BACKOFF_FB
#: instead (settings.py:worker_wrapper), to get the 11 GB cards.
BACKOFF_FB_PY312 = tk.Path("/work/asr4/lkleppel/tools/backoff_fb")
#: mann's op (same source) plus LM-transparent silence states (2026-11-16, lkleppel):
#: backoff_fb_ref.SilenceTopology, used through backoff_fb_graph.SilenceSpec. Built in
#: mann's image (python 3.11, CUDA 12, sm_61 to sm_89) like BACKOFF_FB, for the GPU
#: epochs; the op's whole suite plus tests/test_silence.py pass on a GTX 1080 and an
#: RTX 2080 (999 passed, 9 skipped). The untouched source it started from is
#: /work/asr4/lkleppel/tools/backoff_fb_silence_base.
BACKOFF_FB_SILENCE = tk.Path("/work/asr4/lkleppel/tools/backoff_fb_silence")
