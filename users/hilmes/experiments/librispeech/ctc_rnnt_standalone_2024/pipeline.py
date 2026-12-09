"""
Pipeline parts to create the necessary jobs for training / forwarding / search etc...
"""

import copy
import enum
from dataclasses import dataclass, asdict
import os.path
from typing import Any, Dict, List, Optional, Tuple, Union

from sisyphus import tk

from i6_core.corpus.convert import CorpusToStmJob
from i6_core.recognition.scoring import ScliteJob

from i6_core.returnn.config import ReturnnConfig
from i6_core.returnn.search import SearchWordsToCTMJob
from i6_core.returnn.training import ReturnnTrainingJob, AverageTorchCheckpointsJob, GetBestPtCheckpointJob
from i6_core.returnn.forward import ReturnnForwardJobV2

from i6_experiments.common.setups.returnn.datasets import Dataset

from .config import get_forward_config, get_training_config, get_prior_config, TrainingDatasets, serialize_forward, get_mem_init_config, get_prune_config
from .default_tools import SCTK_BINARY_PATH, RETURNN_EXE, MINI_RETURNN_ROOT


@dataclass
class ASRModel:
    checkpoint: tk.Path
    net_args: Dict[str, Any]
    network_module: str
    prior_file: Optional[tk.Path]
    prefix_name: Optional[str]


def search_single(
    prefix_name: str,
    returnn_config: ReturnnConfig,
    checkpoint: tk.Path,
    recognition_dataset: Dataset,
    recognition_bliss_corpus: tk.Path,
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    mem_rqmt: float = 14,
    use_gpu: bool = False,
    additional_output_files: Optional[List[str]] = None,
):
    """
    Run search for a specific test dataset

    :param prefix_name: prefix folder path for alias and output files
    :param returnn_config: the RETURNN config to be used for forwarding
    :param Checkpoint checkpoint: path to RETURNN PyTorch model checkpoint
    :param recognition_dataset: Dataset to perform recognition on
    :param recognition_bliss_corpus: path to bliss file used as Sclite evaluation reference
    :param returnn_exe: The python executable to run the job with (when using container just "python3")
    :param returnn_root: Path to a checked out RETURNN repository
    :param mem_rqmt: some search jobs might need more memory
    :param use_gpu: if to do GPU decoding
    :param additional_output_files: extra files the forward/decoder writes into the job dir,
        declared as job outputs and registered (e.g. energy_report.pkl)
    """
    returnn_config = copy.deepcopy(returnn_config)
    returnn_config.config["forward"] = recognition_dataset.as_returnn_opts()
    search_job = ReturnnForwardJobV2(
        model_checkpoint=checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=mem_rqmt,
        time_rqmt=24,
        device="gpu" if use_gpu else "cpu",
        cpu_rqmt=8 if mem_rqmt < 30 else 16,  # CPU forward uses all of them (rasr_ctc_v1 init hook)
        # cpu_rqmt=(8 if use_gpu else 2) if mem_rqmt < 30 else 16,  # 2-core variant 2026-09-29, Slurm caps job count not cores
        returnn_python_exe=returnn_exe,
        returnn_root=returnn_root,
        output_files=["search_out.py"] + (additional_output_files or []),
    )
    search_job.add_alias(prefix_name + "/search_job")
    for output_file in additional_output_files or []:
        tk.register_output(prefix_name + "/" + output_file, search_job.out_files[output_file])

    search_ctm = SearchWordsToCTMJob(
        recog_words_file=search_job.out_files["search_out.py"],
        bliss_corpus=recognition_bliss_corpus,
    ).out_ctm_file

    stm_file = CorpusToStmJob(bliss_corpus=recognition_bliss_corpus).out_stm_path

    sclite_job = ScliteJob(ref=stm_file, hyp=search_ctm, sctk_binary_path=SCTK_BINARY_PATH, precision_ndigit=2)
    tk.register_output(prefix_name + "/sclite/wer", sclite_job.out_wer)
    tk.register_output(prefix_name + "/sclite/report", sclite_job.out_report_dir)

    return sclite_job.out_wer, search_job


@tk.block()
def search(
    prefix_name: str,
    forward_config: Dict[str, Any],
    asr_model: ASRModel,
    decoder_module: str,
    decoder_args: Dict[str, Any],
    test_dataset_tuples: Dict[str, Tuple[Dataset, tk.Path]],
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    use_gpu: bool = False,
    import_memristor: bool = False,
    debug: bool = False,
    run_rasr: bool = False,
    additional_output_files: Optional[List[str]] = None,
):
    """
    Run search over multiple datasets and collect statistics

    :param prefix_name: prefix folder path for alias and output files
    :param forward_config: returnn config parameter for the forward job
    :param asr_model: the ASRModel from the training
    :param decoder_module: path to the file containing the decoder definition
    :param decoder_args: arguments for the decoding forward_init_hook
    :param test_dataset_tuples: tuple of (Dataset, tk.Path) for the dataset object and the reference bliss
    :param returnn_exe: The python executable to run the job with (when using container just "python3")
    :param returnn_root: Path to a checked out RETURNN repository
    :param use_gpu: run search with GPU
    """
    if asr_model.prior_file is not None:
        decoder_args["config"]["prior_file"] = asr_model.prior_file

    if ("_newsynap_noisefix_" in prefix_name or "_newsynap_noisefree_" in prefix_name) and import_memristor:
        # v4 = v3 + corrected shot-noise constants (e/BW matching upstream
        # synaptogen). noisefree runs additionally disable readout noise via
        # the rasr_ctc_v1_batched_fast_nonoise decoder wrapper.
        import_memristor = "new_v4"
    elif "_newsynap_jitfallback_" in prefix_name and import_memristor:
        import_memristor = "new_v3"
    elif "_newsynap_progfast_" in prefix_name and import_memristor:
        # v5 = v3 lineage + cell-programming speedups (branch
        # bene_programming_speedup): bit-exact applyVoltage fixes plus the
        # opt-in parallel programming enabled for the conversion job via
        # SYN_FAST_PROG (see prepare_memristor).
        import_memristor = "new_v5"
    elif "_newsynap_fast_" in prefix_name and import_memristor:
        # v3 = device-adaptive fast path (Triton on >=7.0, TorchScript/NNC on
        # older GPUs), so these runs need no GPU-type pin -- the "real life"
        # setup. NOTE: seeded runs deliberately stay on v2 below (complete,
        # switching would only rehash and recompute them).
        import_memristor = "new_v3"
    elif "_newsynap_" in prefix_name and import_memristor:
        import_memristor = "new"

    returnn_search_config = get_forward_config(
        network_module=asr_model.network_module,
        config=forward_config,
        net_args=asr_model.net_args,
        decoder_args=decoder_args,
        decoder=decoder_module,
        debug=debug,
        import_memristor=import_memristor,
        run_rasr=run_rasr,
        # unhashed_net_args={"run_new_mem": True} if "_test_synaptogenML" in prefix_name else None,
    )

    # use fixed last checkpoint for now, needs more fine-grained selection / average etc. here
    wers = {}
    search_jobs = []
    for key, (test_dataset, test_dataset_reference) in test_dataset_tuples.items():
        search_name = prefix_name + "/%s" % key
        if "hubert_tune" in search_name:
            mem = 30
        elif "width" in search_name:
            mem = 32
            if "2048" in search_name:
                mem += 24
        elif "1024" in search_name:
            mem = 40
        else:
            mem = 16
        wers[search_name], search_job = search_single(
            search_name,
            returnn_search_config,
            asr_model.checkpoint,
            test_dataset,
            test_dataset_reference,
            returnn_exe,
            returnn_root,
            use_gpu=use_gpu,
            mem_rqmt=mem,
            additional_output_files=additional_output_files,
        )
        if import_memristor is True or import_memristor == "energy":
            search_job.rqmt["time"] += 24 * 4  # 4 additional days
        if import_memristor == "new" and "_newsynap_seeded_" in prefix_name:
            search_job.rqmt["time"] += 24  # standard path w8 may exceed 24h even on A10
        if "_hpctest_" in prefix_name:
            # HPC (CLAIX) speed smoke test: sis_itc_helper's run_job.sh passes
            # rqmt time as the remote walltime; keep it below 12h so the job is
            # scheduled onto the c25g partition. Overrides any bump above.
            search_job.rqmt["time"] = 11
        search_jobs.append(search_job)

    return search_jobs, wers


def search_single_multi(
    prefix_name: str,
    returnn_config: ReturnnConfig,
    checkpoint: tk.Path,
    recognition_dataset: Dataset,
    recognition_bliss_corpus: tk.Path,
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    lm_scales: List[float],
    prior_scales: List[float],
    num_search_workers: int,
    mem_rqmt: float = 14,
    time_rqmt: float = 24,
    cpu_rqmt: Optional[int] = None,
    use_gpu: bool = False,
):
    """
    Run one forward job that computes posteriors once and applies a whole grid of
    (lm_scale, prior_scale) combinations, then score every combination separately.

    :param prefix_name: prefix folder path for alias and output files (already dataset-specific)
    :param returnn_config: the RETURNN config to be used for forwarding (multi decoder)
    :param checkpoint: path to RETURNN PyTorch model checkpoint
    :param recognition_dataset: Dataset to perform recognition on
    :param recognition_bliss_corpus: path to bliss file used as Sclite evaluation reference
    :param returnn_exe: python executable
    :param returnn_root: RETURNN repository
    :param lm_scales: lm scales of the grid (one SearchAlgorithm each)
    :param prior_scales: prior scales of the grid
    :param num_search_workers: number of parallel search worker processes (one LM each)
    :param mem_rqmt: job memory requirement
    :param time_rqmt: job time requirement in hours
    :param cpu_rqmt: job cpu requirement (defaults to max(8, num_search_workers))
    :param use_gpu: if to do GPU decoding (forward)
    :return: (dict combo_name -> ScliteJob.out_wer, search_job)
    """
    from .pytorch_networks.ctc.decoder.rasr_ctc_v1_batched_multi import get_search_out_filename

    returnn_config = copy.deepcopy(returnn_config)
    returnn_config.config["forward"] = recognition_dataset.as_returnn_opts()

    combos = [(lm, prior) for lm in lm_scales for prior in prior_scales]
    output_files = [get_search_out_filename(lm, prior) for (lm, prior) in combos]

    if cpu_rqmt is None:
        cpu_rqmt = max(8, num_search_workers)

    search_job = ReturnnForwardJobV2(
        model_checkpoint=checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=mem_rqmt,
        time_rqmt=time_rqmt,
        device="gpu" if use_gpu else "cpu",
        cpu_rqmt=cpu_rqmt,
        returnn_python_exe=returnn_exe,
        returnn_root=returnn_root,
        output_files=output_files,
    )
    search_job.add_alias(prefix_name + "/search_job")

    stm_file = CorpusToStmJob(bliss_corpus=recognition_bliss_corpus).out_stm_path

    wers = {}
    for (lm, prior) in combos:
        fname = get_search_out_filename(lm, prior)
        search_ctm = SearchWordsToCTMJob(
            recog_words_file=search_job.out_files[fname],
            bliss_corpus=recognition_bliss_corpus,
        ).out_ctm_file
        sclite_job = ScliteJob(ref=stm_file, hyp=search_ctm, sctk_binary_path=SCTK_BINARY_PATH, precision_ndigit=2)
        combo_name = "search_lm%s_prior%s" % (lm, prior)
        tk.register_output(prefix_name + "/%s/sclite/wer" % combo_name, sclite_job.out_wer)
        tk.register_output(prefix_name + "/%s/sclite/report" % combo_name, sclite_job.out_report_dir)
        wers[combo_name] = sclite_job.out_wer

    return wers, search_job


def search_multi(
    prefix_name: str,
    forward_config: Dict[str, Any],
    asr_model: "ASRModel",
    decoder_module: str,
    decoder_args: Dict[str, Any],
    test_dataset_tuples: Dict[str, Tuple[Dataset, tk.Path]],
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    lm_scales: List[float],
    prior_scales: List[float],
    num_search_workers: int,
    use_gpu: bool = False,
    import_memristor: bool = False,
    debug: bool = False,
):
    """
    Multi-scale counterpart of :func:`search`. One forward job per dataset computes the
    posteriors once and sweeps the whole (lm_scale, prior_scale) grid; each combination is
    scored independently.

    :param prefix_name: prefix folder path for alias and output files (training name)
    :param forward_config: returnn config parameter for the forward job
    :param asr_model: the ASRModel from the training
    :param decoder_module: dotted module name of the multi decoder
    :param decoder_args: arguments for the decoding forward_init_hook (must carry the scale grid)
    :param test_dataset_tuples: tuple of (Dataset, bliss) per dataset key
    :param lm_scales: lm scales of the grid
    :param prior_scales: prior scales of the grid
    :param num_search_workers: number of parallel search worker processes (one LM each)
    :return: (search_jobs, wers) with wers keyed prefix/search_lm{X}_prior{Y}/{dataset}
    """
    import math

    if asr_model.prior_file is not None:
        decoder_args["config"]["prior_file"] = asr_model.prior_file

    if ("_newsynap_noisefix_" in prefix_name or "_newsynap_noisefree_" in prefix_name) and import_memristor:
        # v4 = v3 + corrected shot-noise constants (e/BW matching upstream
        # synaptogen). noisefree runs additionally disable readout noise via
        # the rasr_ctc_v1_batched_fast_nonoise decoder wrapper.
        import_memristor = "new_v4"
    elif "_newsynap_jitfallback_" in prefix_name and import_memristor:
        import_memristor = "new_v3"
    elif "_newsynap_progfast_" in prefix_name and import_memristor:
        # v5 = v3 lineage + cell-programming speedups (branch
        # bene_programming_speedup): bit-exact applyVoltage fixes plus the
        # opt-in parallel programming enabled for the conversion job via
        # SYN_FAST_PROG (see prepare_memristor).
        import_memristor = "new_v5"
    elif "_newsynap_fast_" in prefix_name and import_memristor:
        # v3 = device-adaptive fast path (Triton on >=7.0, TorchScript/NNC on
        # older GPUs), so these runs need no GPU-type pin -- the "real life"
        # setup. NOTE: seeded runs deliberately stay on v2 below (complete,
        # switching would only rehash and recompute them).
        import_memristor = "new_v3"
    elif "_newsynap_" in prefix_name and import_memristor:
        import_memristor = "new"

    returnn_search_config = get_forward_config(
        network_module=asr_model.network_module,
        config=forward_config,
        net_args=asr_model.net_args,
        decoder_args=decoder_args,
        decoder=decoder_module,
        debug=debug,
        import_memristor=import_memristor,
        run_rasr=True,
    )

    n_lm = len(lm_scales)
    n_prior = len(prior_scales)
    workers = max(1, min(num_search_workers, n_lm))
    # forward dominates; add a conservative per-combination search budget on top of a base.
    per_search_h = 1.0  # measured ~0.56 h per (lm,prior) over one dev set, rounded up
    # time_rqmt = 24 + math.ceil(n_lm / workers) * n_prior * per_search_h  # = 29 h; 27 TIMEOUTs on gpu_11gb 2026-08-30
    time_rqmt = max(48, 24 + math.ceil(n_lm / workers) * n_prior * per_search_h)
    # same as the old single-scale jobs for now; bump manually to fit W resident LMs.
    # heuristic once calibrated (W workers hold ~W LMs at once): mem_rqmt = 16 + workers * 6
    # mem_rqmt = 16  # measured MaxRSS 17-34 GB -> Slurm packed 3 jobs per 62 GB node, search 5-7x slower
    # mem_rqmt = 32  # rqmt only, no rehash; <= 1 job per 62 GB gpu_11gb node
    # 2026-09-08: 764-job audit -- "5-7x" not reproduced (config/GPU-type confound); real cgroup
    # peak 7-14 GB, 0 OOMs. 24 GB = 2 jobs / 62 GB node. Monitored by multi_mem_watch.py.
    mem_rqmt = 24  # rqmt only, no rehash

    wers = {}
    search_jobs = []
    for key, (test_dataset, test_dataset_reference) in test_dataset_tuples.items():
        combo_wers, search_job = search_single_multi(
            prefix_name + "/%s" % key,
            returnn_search_config,
            asr_model.checkpoint,
            test_dataset,
            test_dataset_reference,
            returnn_exe,
            returnn_root,
            lm_scales=lm_scales,
            prior_scales=prior_scales,
            num_search_workers=workers,
            mem_rqmt=mem_rqmt,
            time_rqmt=time_rqmt,
            cpu_rqmt=max(8, workers),
            use_gpu=use_gpu,
        )
        if import_memristor is True or import_memristor == "energy":
            search_job.rqmt["time"] += 24 * 4  # additional headroom for the memristor forward
        for combo_name, wer in combo_wers.items():
            # keep the key structure identical to the single-scale path so the report regex matches
            wers[prefix_name + "/%s/%s" % (combo_name, key)] = wer
        search_jobs.append(search_job)

    return search_jobs, wers


@tk.block()
def compute_prior(
    prefix_name: str,
    returnn_config: ReturnnConfig,
    checkpoint: tk.Path,
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    mem_rqmt: int = 16,
):
    """
    Run search for a specific test dataset

    :param prefix_name: prefix folder path for alias and output files
    :param returnn_config: the RETURNN config to be used for forwarding
    :param Checkpoint checkpoint: path to RETURNN PyTorch model checkpoint
    :param returnn_exe: The python executable to run the job with (when using container just "python3")
    :param returnn_root: Path to a checked out RETURNN repository
    :param mem_rqmt: override the default memory requirement
    """
    search_job = ReturnnForwardJobV2(
        model_checkpoint=checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=mem_rqmt,
        time_rqmt=12,
        device="gpu",
        cpu_rqmt=8,
        returnn_python_exe=returnn_exe,
        returnn_root=returnn_root,
        output_files=["prior.txt"],
    )
    search_job.has_priority = True
    if "hubert_tune_v2" in prefix_name:
        search_job.rqmt["time"] += 12
        search_job.rqmt["gpu_mem"] = 24
    search_job.add_alias(prefix_name + "/prior_job")
    return search_job.out_files["prior.txt"]


@tk.block()
def prepare_memristor(
    prefix_name: str,
    returnn_config: ReturnnConfig,
    checkpoint: tk.Path,
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    mem_rqmt: int = 24,
    cpu_rqmt: int = 32,
):
    """
    Run search for a specific test dataset

    :param prefix_name: prefix folder path for alias and output files
    :param returnn_config: the RETURNN config to be used for forwarding
    :param Checkpoint checkpoint: path to RETURNN PyTorch model checkpoint
    :param returnn_exe: The python executable to run the job with (when using container just "python3")
    :param returnn_root: Path to a checked out RETURNN repository
    :param mem_rqmt: override the default memory requirement
    """
    search_job = ReturnnForwardJobV2(
        model_checkpoint=checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=mem_rqmt,
        time_rqmt=72,
        device="cpu",
        cpu_rqmt=cpu_rqmt,
        returnn_python_exe=returnn_exe,
        returnn_root=returnn_root,
        output_files=["converted_model.pt"],
    )
    if any(str(x) in prefix_name for x in [1536]):
        search_job.rqmt["mem"] += 24
    if any(str(x) in prefix_name for x in [2048]):
        search_job.rqmt["mem"] += 36

    search_job.add_alias(prefix_name + "/prepare_mem_job")
    # Enable the opt-in parallel programming path inside the conversion job
    # (since the 2026-08-10 default-pin switch the default SynaptogenML content
    # supports it; older pins ignore the env harmlessly). The workers pin their
    # BLAS to a single thread themselves. 8 workers / 8 CPUs: requests sized to
    # the 8-CPU slots the user's other forward jobs cycle through -- larger
    # requests starve at QOSMaxCpuPerUserLimit with no backfill reservation.
    # set_env and rqmt are not hashed -> no job re-runs from this.
    search_job.set_env("SYN_FAST_PROG", "8")
    search_job.rqmt["cpu"] = 8
    search_job.set_keep_value(10)
    # search_job.set_vis_name(prefix_name + "/prior_job")
    return search_job.out_files["converted_model.pt"]

@tk.block()
def apply_weight_pruning(
    prefix_name: str,
    returnn_config: ReturnnConfig,
    checkpoint: tk.Path,
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    mem_rqmt: int = 8,
):
    prune_job = ReturnnForwardJobV2(
        model_checkpoint=checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=mem_rqmt,
        time_rqmt=2,
        device="cpu",
        cpu_rqmt=4,
        returnn_python_exe=returnn_exe,
        returnn_root=returnn_root,
        output_files=["pruned_model.pt"],
    )
    prune_job.add_alias(prefix_name + "/prune_weights_job")
    prune_job.set_keep_value(10)
    return prune_job.out_files["pruned_model.pt"]


@tk.block()
def compute_statistics(
    prefix_name: str,
    returnn_config: ReturnnConfig,
    checkpoint: tk.Path,
    returnn_exe: tk.Path,
    returnn_root: tk.Path,
    mem_rqmt: int = 24,
    cpu_rqmt: int = 8,
    device: str = "cpu",
    output_file: str = "stats.pkl"
):
    """
    Get statistics for a specific dataset

    :param prefix_name: prefix folder path for alias and output files
    :param returnn_config: the RETURNN config to be used for forwarding
    :param Checkpoint checkpoint: path to RETURNN PyTorch model checkpoint
    :param returnn_exe: The python executable to run the job with (when using container just "python3")
    :param returnn_root: Path to a checked out RETURNN repository
    :param mem_rqmt: override the default memory requirement
    """
    search_job = ReturnnForwardJobV2(
        model_checkpoint=checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=mem_rqmt,
        time_rqmt=72,
        device=device,
        cpu_rqmt=cpu_rqmt,
        returnn_python_exe=returnn_exe,
        returnn_root=returnn_root,
        output_files=[output_file],
    )
    if output_file == "stats.pkl":
        search_job.add_alias(prefix_name + "/compute_mhsa_statistics")
    else:
        search_job.add_alias(prefix_name + f"/compute_mhsa_statistics_{output_file}")
    search_job.rqmt['gpu_mem'] = 48
    search_job.set_keep_value(10)
    # search_job.set_vis_name(prefix_name + "/prior_job")
    return search_job.out_files[output_file]


def training(training_name, datasets, train_args, num_epochs, returnn_exe, returnn_root, device="gpu"):
    """
    :param training_name:
    :param datasets:
    :param train_args:
    :param num_epochs:
    :param returnn_exe: The python executable to run the job with (when using container just "python3")
    :param returnn_root: Path to a checked out RETURNN repository
    """
    returnn_config = get_training_config(training_datasets=datasets, **train_args)
    default_rqmt = {
        "mem_rqmt": 24,
        "time_rqmt": 168,
        "cpu_rqmt": 6,
        "log_verbosity": 5,
        "returnn_python_exe": returnn_exe,
        "returnn_root": returnn_root,
    }

    train_job = ReturnnTrainingJob(returnn_config=returnn_config, num_epochs=num_epochs, device=device, **default_rqmt)
    train_job.add_alias(training_name + "/training")
    tk.register_output(training_name + "/learning_rates", train_job.out_learning_rates)
    return train_job


def prepare_asr_model(
    training_name,
    train_job,
    train_args,
    with_prior,
    datasets: Optional[TrainingDatasets] = None,
    get_specific_checkpoint: Optional[int] = None,
    get_best_averaged_checkpoint: Optional[Tuple[int, str]] = None,
    get_last_averaged_checkpoint: Optional[int] = None,
    prior_config: Optional[Dict[str, Any]] = None,
    prune_weights: bool = False,
    split_preparation: bool = False,
    split_args: Optional[Dict[str, Any]] = None,
):
    """
    :param training_name:
    :param train_job: output of training
    :param train_args: same args as for training
    :param with_prior: If prior should be used (yes for CTC, no for RNN-T)
    :param datasets: Needed if with_prior == True
    :param get_specific_checkpoint: return a specific epoch (set one get_*)
    :param get_best_averaged_checkpoint: return the average with (n checkpoints, loss-key), n checkpoints can be 1
    :param get_last_averaged_checkpoint: return the average of the last n checkpoints
    :param prior_config: if with_prior is true, can be used to add Returnn config parameters for the prior compute job
    :return:
    """

    params = [get_specific_checkpoint, get_last_averaged_checkpoint, get_best_averaged_checkpoint]
    assert sum([p is not None for p in params]) == 1
    assert not with_prior or datasets is not None

    if get_best_averaged_checkpoint is not None:
        num_checkpoints, loss_key = get_best_averaged_checkpoint
        checkpoints = []
        for index in range(num_checkpoints):
            best_job = GetBestPtCheckpointJob(
                train_job.out_model_dir,
                train_job.out_learning_rates,
                key=loss_key,
                index=index,
            )
            best_job.add_alias(training_name + f"/get_best_job_{index}")
            checkpoints.append(best_job.out_checkpoint)
        if num_checkpoints > 1:
            # perform averaging
            avg = AverageTorchCheckpointsJob(
                checkpoints=checkpoints, returnn_python_exe=RETURNN_EXE, returnn_root=MINI_RETURNN_ROOT
            )
            avg.rqmt["mem"] = 8
            checkpoint = avg.out_checkpoint
            training_name = training_name + "/avg_best_%i_cpkt" % num_checkpoints
        else:
            # we only have one
            checkpoint = checkpoints[0]
            training_name = training_name + "/best_cpkt"
    elif get_last_averaged_checkpoint is not None:
        assert get_last_averaged_checkpoint >= 2, "For the single last checkpoint use get_specific_checkpoint instead"
        num_checkpoints = len(train_job.out_checkpoints)
        avg = AverageTorchCheckpointsJob(
            checkpoints=[train_job.out_checkpoints[num_checkpoints - i] for i in range(get_last_averaged_checkpoint)],
            returnn_python_exe=RETURNN_EXE,
            returnn_root=MINI_RETURNN_ROOT,
        )
        checkpoint = avg.out_checkpoint
        training_name = training_name + "/avg_last_%i_cpkt" % num_checkpoints
    else:
        checkpoint = train_job.out_checkpoints[get_specific_checkpoint]
        training_name = training_name + "/ep_%i_cpkt" % get_specific_checkpoint

    prior_file = None
    import_memristor = (prior_config or {}).pop("import_memristor", False)
    if with_prior:
        returnn_config = get_prior_config(
            training_datasets=datasets,
            network_module=train_args["network_module"],
            config=prior_config if prior_config is not None else {},
            net_args=train_args["net_args"],
            unhashed_net_args=train_args.get("unhashed_net_args", None),
            debug=train_args.get("debug", False),
            import_memristor=import_memristor,
        )
        prior_file = compute_prior(
            training_name,
            returnn_config,
            checkpoint=checkpoint,
            returnn_exe=RETURNN_EXE,
            returnn_root=MINI_RETURNN_ROOT,
        )
        tk.register_output(training_name + "/prior.txt", prior_file)
    # else:
    #     if prior_config is not None:
    #         raise ValueError("prior_config can only be set if with_prior is True")

    if prune_weights:
        assert datasets is not None
        prune_config = get_prune_config(
            training_datasets=datasets,
            network_module=train_args["network_module"],
            config={},
            net_args=train_args["net_args"],
            unhashed_net_args=train_args.get("unhashed_net_args", None),
            debug=train_args.get("debug", False),
            import_memristor=import_memristor,
        )
        checkpoint = apply_weight_pruning(
            training_name,
            prune_config,
            checkpoint=checkpoint,
            returnn_exe=RETURNN_EXE,
            returnn_root=MINI_RETURNN_ROOT,
        )

    if split_preparation:
        assert split_args is not None
        mem_init_config = get_mem_init_config(
            training_datasets=datasets,
            network_module=split_args['network_module'],
            config=prior_config if prior_config is not None else {},
            net_args=split_args["net_args"],
            unhashed_net_args=split_args.get("unhashed_net_args", None),
            debug=split_args.get("debug", False),
            import_memristor=import_memristor,
        )
        checkpoint = prepare_memristor(
            training_name,
            mem_init_config,
            checkpoint=checkpoint,
            returnn_exe=RETURNN_EXE,
            returnn_root=MINI_RETURNN_ROOT,
        )

    asr_model = ASRModel(
        checkpoint=checkpoint,
        network_module=train_args["network_module"],
        net_args=train_args["net_args"],
        prior_file=prior_file,
        prefix_name=training_name,
    )

    return asr_model


def generate_kd_hypothesis(
    prefix_name: str,
    train_job: ReturnnTrainingJob,
    train_args,
    train_data: TrainingDatasets,
    checkpoint: Union[int, str],
    decoder_config,
    prior_scale: float,
    lm_scale: float,
    train_referece: Optional[tk.Path] = None,
    decoder: str = "ctc.decoder.flashlight_ctc_kdhyps",
    debug=False,
):
    decoder_config = copy.deepcopy(decoder_config)
    decoder_config.lm_weight = lm_scale
    decoder_config.prior_scale = prior_scale
    if checkpoint == "best4":
        asr_model = prepare_asr_model(
            prefix_name,
            train_job,
            train_args,
            with_prior=True,
            datasets=train_data,
            get_best_averaged_checkpoint=(4, "dev_loss_ctc"),
        )
    else:
        asr_model = prepare_asr_model(
            prefix_name, train_job, train_args, with_prior=True, datasets=train_data, get_specific_checkpoint=checkpoint
        )
    decoder_args = {"config": asdict(decoder_config), "extra_config": {"print_rtf": False, "print_hypothesis": False}}
    decoder_args["config"]["prior_file"] = asr_model.prior_file
    returnn_search_config = get_forward_config(
        network_module=asr_model.network_module,
        config={},
        net_args=asr_model.net_args,
        decoder_args=decoder_args,
        decoder=decoder,
        debug=debug,
    )
    returnn_config = copy.deepcopy(returnn_search_config)
    returnn_config.config["forward"] = copy.deepcopy(train_data.train.as_returnn_opts())
    del returnn_config.config["forward"]["datasets"]["zip_dataset"]["partition_epoch"]
    returnn_config.config["forward"]["datasets"]["zip_dataset"]["seq_ordering"] = "sorted"
    returnn_config.config["batch_size"] = 250 * 16000
    search_job = ReturnnForwardJobV2(
        model_checkpoint=asr_model.checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=10,
        time_rqmt=168,
        device="gpu",
        cpu_rqmt=2,
        returnn_python_exe=RETURNN_EXE,
        returnn_root=MINI_RETURNN_ROOT,
        output_files=["search_out.py", "n_best_probs.py"],
    )
    prefix_name = prefix_name + "/search_lm%.1f_prior%.1f" % (lm_scale, prior_scale)
    search_job.add_alias(prefix_name + "/n_best_probs_job")

    if train_referece is not None:
        search_ctm_job = SearchWordsToCTMJob(
            recog_words_file=search_job.out_files["search_out.py"],
            bliss_corpus=train_referece,
        )
        search_ctm_job.add_alias(prefix_name + "/ctm_job")
        search_ctm = search_ctm_job.out_ctm_file

        stm_file = CorpusToStmJob(bliss_corpus=train_referece).out_stm_path

        sclite_job = ScliteJob(ref=stm_file, hyp=search_ctm, sctk_binary_path=SCTK_BINARY_PATH, precision_ndigit=3)
        sclite_job.add_alias(prefix_name + "/sclite_job")
        tk.register_output(prefix_name + "/sclite/wer", sclite_job.out_wer)
        tk.register_output(prefix_name + "/sclite/report", sclite_job.out_report_dir)

    return search_job.out_files["n_best_probs.py"], asr_model.prior_file, asr_model.checkpoint


def calculate_blank_counts(
    prefix_name: str,
    train_job: ReturnnTrainingJob,
    train_args,
    train_data: TrainingDatasets,
    checkpoint: Union[int, str],
    debug=False,
):
    if checkpoint == "best4":
        asr_model = prepare_asr_model(
            prefix_name,
            train_job,
            train_args,
            with_prior=True,
            datasets=train_data,
            get_best_averaged_checkpoint=(4, "dev_loss_ctc"),
        )
    else:
        asr_model = prepare_asr_model(
            prefix_name, train_job, train_args, with_prior=True, datasets=train_data, get_specific_checkpoint=checkpoint
        )
    post_config = {
        "num_workers_per_gpu": 2,
    }

    base_config = {
        #############
        "batch_size": 500 * 16000,
        "max_seqs": 240,
        #############
        "forward": copy.deepcopy(train_data.cv.as_returnn_opts()),
    }
    config = {**base_config, **copy.deepcopy({})}
    post_config["backend"] = "torch"

    serializer = serialize_forward(
        network_module=train_args["network_module"],
        net_args=train_args["net_args"],
        unhashed_net_args=train_args.get("unhashed_net_args", None),
        forward_module=None,  # same as network
        forward_step_name="calc_blank",
        forward_init_args=None,
        unhashed_forward_init_args=None,
        debug=debug,
    )
    returnn_config = ReturnnConfig(config=config, post_config=post_config, python_epilog=[serializer])
    search_job = ReturnnForwardJobV2(
        model_checkpoint=asr_model.checkpoint,
        returnn_config=returnn_config,
        log_verbosity=5,
        mem_rqmt=10,
        time_rqmt=2,
        device="cpu",
        cpu_rqmt=8,
        returnn_python_exe=RETURNN_EXE,
        returnn_root=MINI_RETURNN_ROOT,
        output_files=["blank_counts.pkl"],
    )
    search_job.add_alias(prefix_name + "/calculate_blank_counts")
    return search_job.out_files["blank_counts.pkl"]
