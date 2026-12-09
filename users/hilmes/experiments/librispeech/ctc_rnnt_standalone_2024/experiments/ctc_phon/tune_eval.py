from ...default_tools import RETURNN_EXE, MINI_RETURNN_ROOT
from ...pipeline import search, search_multi, ASRModel, prepare_asr_model
from ...pytorch_networks.ctc.decoder.flashlight_ctc_v1 import DecoderConfig
from ...pytorch_networks.ctc.decoder.rasr_ctc_v1 import DecoderConfig as RasrDecoderConfig
from typing import List, Optional, Dict, Any, List, Union, Tuple
from ...data.common import TrainingDatasets
from dataclasses import dataclass, asdict
import copy
from i6_core.tools.parameter_tuning import GetOptimalParametersAsVariableJob
from sisyphus import tk
from sisyphus.tools import extract_paths
from i6_core.returnn.training import ReturnnTrainingJob
import os
from i6_core.rasr.config import WriteRasrConfigJob

default_returnn = {
    "returnn_exe": RETURNN_EXE,
    "returnn_root": MINI_RETURNN_ROOT,
}


def eval_model(
    training_name: str,
    train_job: ReturnnTrainingJob,
    train_args: Dict[str, Any],
    train_data: TrainingDatasets,
    decoder_config: DecoderConfig,
    dev_dataset_tuples: Dict[str, Any],
    result_dict: Optional[Dict[str, Any]] = None,
    lm_scales: Optional[List[Union[float, Tuple[tk.Path, str]]]] = None,
    prior_scales: Optional[List[float]] = None,
    specific_epoch: Optional[Union[int, List]] = None,
    decoder_module: str = "ctc.decoder.flashlight_ctc_v1",
    loss_name: str = "dev_loss_ctc",
    use_gpu: bool = False,
    extra_forward_config: Optional[dict[str, Any]] = None,
    run_best_4: bool = True,
    run_best: bool = True,
    run_test: bool = False,
    test_dataset_tuples: Optional[Dict[str, Any]] = None,
    prior_args: Optional[Dict[str, Any]] = None,
    import_memristor: bool = False,
    run_search_on_hpc: bool = False,
    get_best_params: bool = False,
    run_rasr: bool = False,
    split_mem_init: bool = False,
    search_gpu: Optional[int] = None,
    search_gpu_type: Optional[str] = None,
    search_gpu_strict: bool = False,
    split_args: Optional = None,
    with_prior: bool = True,
    prune_weights: bool = False,
    run_rasr_multi: bool = False,
    num_search_workers: int = 8,
    recog_network_module: Optional[str] = None,
    extra_decoder_args: Optional[Dict[str, Any]] = None,
    additional_search_output_files: Optional[List[str]] = None,
    search_output_collector: Optional[Dict[str, Any]] = None,
    search_job_collector: Optional[Dict[str, Any]] = None,
):
    """
    :param search_output_collector: if given, filled with {filename: tk.Path} for the
        additional_search_output_files of the search jobs (last search wins per file)
    :param search_job_collector: if given, filled with {<search name>/<dataset>: search job}
        (same keys as the WER dict) and {<training_name>/<epoch>/prior: prior file}; not hashed
    :param recog_network_module: overrides the network module for the recognition only
        (prior/conversion jobs keep the train_args/prior_args module and stay cached);
        "_mem_inited" is appended like for the regular module when split_mem_init is set
    :param extra_decoder_args: merged into decoder_args next to "config" (hashed),
        e.g. {"energy": {...}} for the energy measurement decoders
    :param additional_search_output_files: extra declared output files of the search jobs
    """
    if specific_epoch is None:
        specific_epoch = train_job.returnn_config.post_config["num_epochs"]
    if isinstance(specific_epoch, int):
        specific_epoch = [specific_epoch]
    if lm_scales is None:
        lm_scales = [2.0, 2.2, 2.4, 2.6, 2.8]
    if prior_scales is None:
        prior_scales = [0.7, 0.9]
    if result_dict is None:
        result_dict = {}
    debug = train_args.get("debug", False)
    for epoch in specific_epoch:
        asr_model = prepare_asr_model(
            training_name + f"/{epoch}",
            train_job,
            train_args if prior_args is None else prior_args,
            with_prior=with_prior,
            datasets=train_data,
            get_specific_checkpoint=epoch,
            # prior/prune/conversion always use the standard memristor lib (value
            # True), so e.g. an import_memristor="energy" recognition shares those
            # jobs with the plain eval. Sole exception: "new_v5" changes the
            # PROGRAMMING itself, so it must reach the conversion config (a shared
            # default-pin conversion would silently bypass the fast programming).
            prior_config={
                "import_memristor": import_memristor
                # if import_memristor in ("new_v5", "new_v7")  # new_v7: tiled conv2d class needed at conversion
                # if import_memristor in ("new_v5", "new_v7", "new_v9")  # new_v9: device backends program the cells
                if import_memristor in ("new_v5", "new_v7", "new_v9", "new_v10")  # v9 / v10: device backends program the cells
                else True
            }
            if import_memristor
            else None,
            prune_weights=prune_weights,
            split_preparation=split_mem_init,
            split_args=(split_args or train_args) if split_mem_init else None, # TODO: this means that the converter settings are actually part of the init
        )
        if prior_args is not None:
            asr_model.net_args = train_args["net_args"]
            asr_model.network_module = train_args["network_module"]
        if split_mem_init is True:
            asr_model.network_module += "_mem_inited"
        if recog_network_module is not None:
            asr_model.network_module = recog_network_module + ("_mem_inited" if split_mem_init is True else "")
        if search_job_collector is not None and asr_model.prior_file is not None:
            search_job_collector[training_name + f"/{epoch}/prior"] = asr_model.prior_file
        res, best_params = tune_and_evaluate_helper(
            training_name + f"/{epoch}",
            asr_model,
            decoder_config,
            lm_scales=lm_scales,
            prior_scales=prior_scales,
            dev_dataset_tuples=dev_dataset_tuples,
            decoder_module=decoder_module,
            use_gpu=use_gpu,
            debug=debug,
            extra_forward_config=extra_forward_config,
            run_test=run_test,
            test_dataset_tuples=test_dataset_tuples,
            import_memristor=import_memristor,
            run_search_on_hpc=run_search_on_hpc,
            get_best_params=get_best_params,
            run_rasr=run_rasr,
            search_gpu=search_gpu,
            search_gpu_type=search_gpu_type,
            search_gpu_strict=search_gpu_strict,
            run_rasr_multi=run_rasr_multi,
            num_search_workers=num_search_workers,
            extra_decoder_args=extra_decoder_args,
            additional_search_output_files=additional_search_output_files,
            search_output_collector=search_output_collector,
            search_job_collector=search_job_collector,
        )
        result_dict.update(res)
    if run_best_4 is True:
        asr_model_best4 = prepare_asr_model(
            training_name + "/best4",
            train_job,
            train_args if prior_args is None else prior_args,
            with_prior=with_prior,
            datasets=train_data,
            get_best_averaged_checkpoint=(4, loss_name),
            # prior/prune/conversion always use the standard memristor lib (value
            # True), so e.g. an import_memristor="energy" recognition shares those
            # jobs with the plain eval. Sole exception: "new_v5" changes the
            # PROGRAMMING itself, so it must reach the conversion config (a shared
            # default-pin conversion would silently bypass the fast programming).
            prior_config={
                "import_memristor": import_memristor
                # if import_memristor in ("new_v5", "new_v7")  # new_v7: tiled conv2d class needed at conversion
                # if import_memristor in ("new_v5", "new_v7", "new_v9")  # new_v9: device backends program the cells
                if import_memristor in ("new_v5", "new_v7", "new_v9", "new_v10")  # v9 / v10: device backends program the cells
                else True
            }
            if import_memristor
            else None,
            prune_weights=prune_weights,
        )
        if prior_args is not None:
            asr_model_best4.net_args = train_args["net_args"]
            asr_model_best4.network_module = train_args["network_module"]
        if recog_network_module is not None:
            asr_model_best4.network_module = recog_network_module
        res, _ = tune_and_evaluate_helper(
            training_name + "/best4",
            asr_model_best4,
            decoder_config,
            lm_scales=lm_scales,
            prior_scales=prior_scales,
            dev_dataset_tuples=dev_dataset_tuples,
            decoder_module=decoder_module,
            use_gpu=use_gpu,
            debug=debug,
            extra_forward_config=extra_forward_config,
            run_test=run_test,
            test_dataset_tuples=test_dataset_tuples,
            import_memristor=import_memristor,
            run_rasr=run_rasr,
            search_gpu=search_gpu,
            search_gpu_type=search_gpu_type,
            search_gpu_strict=search_gpu_strict,
            extra_decoder_args=extra_decoder_args,
            additional_search_output_files=additional_search_output_files,
            search_output_collector=search_output_collector,
        )
        result_dict.update(res)
    if run_best is True:
        asr_model_best = prepare_asr_model(
            training_name + "/best",
            train_job,
            train_args if prior_args is None else prior_args,
            with_prior=with_prior,
            datasets=train_data,
            get_best_averaged_checkpoint=(1, loss_name),
            # prior/prune/conversion always use the standard memristor lib (value
            # True), so e.g. an import_memristor="energy" recognition shares those
            # jobs with the plain eval. Sole exception: "new_v5" changes the
            # PROGRAMMING itself, so it must reach the conversion config (a shared
            # default-pin conversion would silently bypass the fast programming).
            prior_config={
                "import_memristor": import_memristor
                # if import_memristor in ("new_v5", "new_v7")  # new_v7: tiled conv2d class needed at conversion
                # if import_memristor in ("new_v5", "new_v7", "new_v9")  # new_v9: device backends program the cells
                if import_memristor in ("new_v5", "new_v7", "new_v9", "new_v10")  # v9 / v10: device backends program the cells
                else True
            }
            if import_memristor
            else None,
            prune_weights=prune_weights,
        )
        if prior_args is not None:
            asr_model_best.net_args = train_args["net_args"]
            asr_model_best.network_module = train_args["network_module"]
        if recog_network_module is not None:
            asr_model_best.network_module = recog_network_module
        res, _ = tune_and_evaluate_helper(
            training_name + "/best",
            asr_model_best,
            decoder_config,
            lm_scales=lm_scales,
            prior_scales=prior_scales,
            dev_dataset_tuples=dev_dataset_tuples,
            decoder_module=decoder_module,
            use_gpu=use_gpu,
            debug=debug,
            extra_forward_config=extra_forward_config,
            run_test=run_test,
            test_dataset_tuples=test_dataset_tuples,
            import_memristor=import_memristor,
            run_rasr=run_rasr,
            search_gpu=search_gpu,
            search_gpu_type=search_gpu_type,
            search_gpu_strict=search_gpu_strict,
            extra_decoder_args=extra_decoder_args,
            additional_search_output_files=additional_search_output_files,
            search_output_collector=search_output_collector,
        )
        result_dict.update(res)
    if get_best_params is True:
        return result_dict, best_params
    else:
        return result_dict


def tune_and_evaluate_helper(
    training_name: str,
    asr_model: ASRModel,
    base_decoder_config: Union[DecoderConfig, RasrDecoderConfig],
    lm_scales: List[float],
    prior_scales: List[float],
    dev_dataset_tuples: Dict[str, Any],
    test_dataset_tuples: Optional[Dict[str, Any]] = None,
    decoder_module: str = "ctc.decoder.flashlight_ctc_v1",
    extra_forward_config: Optional[dict[str, Any]] = None,
    use_gpu: bool = False,
    debug: bool = False,
    run_test: bool = False,
    import_memristor: bool = False,
    run_search_on_hpc:bool = False,
    get_best_params: bool = False,
    run_rasr: bool = False,
    search_gpu: Optional[int] = None,
    search_gpu_type: Optional[str] = None,
    search_gpu_strict: bool = False,
    run_rasr_multi: bool = False,
    num_search_workers: int = 8,
    extra_decoder_args: Optional[Dict[str, Any]] = None,
    additional_search_output_files: Optional[List[str]] = None,
    search_output_collector: Optional[Dict[str, Any]] = None,
    search_job_collector: Optional[Dict[str, Any]] = None,
):
    """
    Example helper to execute tuning over lm_scales and prior scales.
    With the best values runs test-clean and test-other.

    This is just a reference helper and can (should) be freely changed, copied, modified etc...

    :param training_name: for alias and output names
    :param asr_model: ASR model to use
    :param base_decoder_config: any decoder config dataclass
    :param lm_scales: lm scales for tuning
    :param prior_scales: prior scales for tuning, same length as lm scales
    :param extra_decoder_args: merged into decoder_args next to "config" (hashed)
    :param additional_search_output_files: extra declared output files of the search jobs
    """
    # temporary (2026-08-15): route ALL memristor GPU searches to the local 48GB queue;
    # rqmt/pin are unhashed, so remove this block to restore the per-call routing below
    if search_gpu is not None or search_gpu_type is not None:
        search_gpu = 48
        search_gpu_type = None
    results = {}
    if run_rasr_multi:
        # Multi-scale path: one forward job computes posteriors once and sweeps the whole grid.
        # Build one written RASR config per lm scale (lm scale baked into the file), then run a
        # single multi decoder job per dataset that applies all (lm, prior) combinations.
        from ...pytorch_networks.ctc.decoder.rasr_ctc_v1_batched_multi import (
            DecoderConfig as MultiRasrDecoderConfig,
        )

        lm_values = [lw[0] if isinstance(lw, tuple) else lw for lw in lm_scales]
        rasr_config_files = []
        for lm_weight in lm_values:
            per_lm_config = copy.deepcopy(base_decoder_config)
            per_lm_config.rasr_config_file.lib_rasr.lm.scale = lm_weight
            rasr_config_files.append(
                WriteRasrConfigJob(per_lm_config.rasr_config_file, per_lm_config.rasr_post_config).out_config
            )

        multi_decoder_config = MultiRasrDecoderConfig(
            rasr_config_files=rasr_config_files,
            lm_scales=list(lm_values),
            prior_scales=list(prior_scales),
            num_search_workers=num_search_workers,
            rasr_post_config=None,
            blank_log_penalty=base_decoder_config.blank_log_penalty,
            prior_file=None,  # injected in search_multi from the trained model
            turn_off_quant=base_decoder_config.turn_off_quant,
        )

        multi_decoder_args = {"config": asdict(multi_decoder_config)}
        if extra_decoder_args:  # key absent by default -> unchanged hashes
            multi_decoder_args.update(extra_decoder_args)
        search_jobs, wers = search_multi(
            training_name,
            forward_config=extra_forward_config or {},
            asr_model=asr_model,
            decoder_module=decoder_module,
            decoder_args=multi_decoder_args,
            test_dataset_tuples=dev_dataset_tuples,
            lm_scales=list(lm_values),
            prior_scales=list(prior_scales),
            num_search_workers=num_search_workers,
            use_gpu=use_gpu,
            import_memristor=import_memristor,
            debug=debug,
            **default_returnn,
        )
        if search_job_collector is not None:
            for key, job in zip(dev_dataset_tuples.keys(), search_jobs):
                search_job_collector[training_name + "/" + key] = job
        if run_search_on_hpc is True:
            for job in search_jobs:
                if not os.path.exists(f"{job._sis_path()}/finished.run.1"):
                    job.hold()
                    job.move_to_hpc = True
                    # RASR reads the lexicon / LM image only via the written
                    # rasr.config, so for the ForwardJob they are transitive
                    # deps that move_job_to_hpc.sh (first-level input/* only)
                    # would miss. Register them as direct inputs so they show
                    # up as input links and get synced. add_input does not
                    # change the job hash.
                    for p in extract_paths(base_decoder_config):
                        job.add_input(p)
        if search_gpu is not None:
            for job in search_jobs:
                job.rqmt["gpu_mem"] = search_gpu
        if search_gpu_type is not None:
            # read by settings.py; plain attribute like move_to_hpc, not hashed
            for job in search_jobs:
                job.pin_gpu_type = search_gpu_type
        if search_gpu_strict:
            # unhashed marker for gpu_queue_balance.py: never move below gpu_mem
            for job in search_jobs:
                job.rqmt["gpu_mem_strict"] = True
        results.update(wers)
        return results, None

    tune_parameters = []
    tune_values_clean = []
    tune_values_other = []
    for lm_weight in lm_scales:
        for prior_scale in prior_scales:
            decoder_config = copy.deepcopy(base_decoder_config)
            if isinstance(lm_weight, tuple):
                lm_weight, search_name = lm_weight
            else:
                search_name = "lm%.1f_prior%.1f" % (lm_weight, prior_scale)
            if not run_rasr:
                decoder_config.lm_weight = lm_weight
            else:
                decoder_config.rasr_config_file.lib_rasr.lm.scale = lm_weight

            decoder_config.prior_scale = prior_scale
            if run_rasr:
                recog_rasr_config_path = WriteRasrConfigJob(
                    decoder_config.rasr_config_file, decoder_config.rasr_post_config
                ).out_config
                decoder_config.rasr_config_file = recog_rasr_config_path
                decoder_config.rasr_post_config = None
            search_name = training_name + f"/search_{search_name}"
            decoder_args = {"config": asdict(decoder_config)}
            if extra_decoder_args:
                decoder_args.update(extra_decoder_args)
            search_jobs, wers = search(
                search_name,
                forward_config=extra_forward_config or {},
                asr_model=asr_model,
                decoder_module=decoder_module,
                decoder_args=decoder_args,
                test_dataset_tuples=dev_dataset_tuples,
                use_gpu=use_gpu,
                import_memristor=import_memristor,
                debug=debug,
                run_rasr=run_rasr,
                additional_output_files=additional_search_output_files,
                **default_returnn,
            )
            if search_output_collector is not None:
                # single-scale, single-dataset callers (energy evals) get the exact file;
                # multi-point sweeps would keep the last search's paths
                for f in additional_search_output_files or []:
                    for job in search_jobs:
                        search_output_collector[f] = job.out_files[f]
            if search_job_collector is not None:
                for key, job in zip(dev_dataset_tuples.keys(), search_jobs):
                    search_job_collector[search_name + "/" + key] = job
            if run_search_on_hpc is True:
                for job in search_jobs:
                    if not os.path.exists(
                        f"{job._sis_path()}/finished.run.1"):  # sync back was successful
                        job.hold()
                        job.move_to_hpc = True
                        # see multi block above: promote rasr.config-internal
                        # resources (lexicon, LM image, ...) to direct inputs
                        # so the HPC mover syncs them; hash-neutral.
                        for p in extract_paths(base_decoder_config):
                            job.add_input(p)
            if search_gpu is not None:
                for job in search_jobs:
                    job.rqmt['gpu_mem'] = search_gpu
            if search_gpu_type is not None:
                for job in search_jobs:
                    job.pin_gpu_type = search_gpu_type
            if search_gpu_strict:
                for job in search_jobs:
                    job.rqmt["gpu_mem_strict"] = True
            tune_parameters.append((lm_weight, prior_scale))
            # tune_values_clean.append((wers[search_name + "/dev-clean"]))
            if search_name + "/dev-other" in wers:
                tune_values_other.append((wers[search_name + "/dev-other"]))
            results.update(wers)
    pick_optimal_params_job = None
    if run_test is True and test_dataset_tuples is not None and False:
        for key, tune_values in [("test-clean", tune_values_clean), ("test-other", tune_values_other)]:
            pick_optimal_params_job = GetOptimalParametersAsVariableJob(
                parameters=tune_parameters, values=tune_values, mode="minimize"
            )
            pick_optimal_params_job.add_alias(training_name + f"/pick_best_{key}")
            decoder_config = copy.deepcopy(base_decoder_config)
            decoder_config.lm_weight = pick_optimal_params_job.out_optimal_parameters[0]
            decoder_config.prior_scale = pick_optimal_params_job.out_optimal_parameters[1]
            search_jobs, wers = search(
                training_name,
                forward_config=extra_forward_config or {},
                asr_model=asr_model,
                decoder_module=decoder_module,
                decoder_args={"config": asdict(decoder_config)},
                test_dataset_tuples={key: test_dataset_tuples[key]},
                use_gpu=use_gpu,
                **default_returnn,
            )
            if search_gpu is not None:
                for job in search_jobs:
                    job.rqmt['gpu_mem'] = search_gpu
        results.update(wers)
    if get_best_params is True:
        pick_optimal_params_job = GetOptimalParametersAsVariableJob(
            parameters=tune_parameters, values=tune_values_other, mode="minimize"
        )
        pick_optimal_params_job.add_alias(training_name + f"/pick_best_get")
    return results, pick_optimal_params_job


from i6_core.util import instanciate_delayed


def build_base_report(report: Dict):
    best_dc = {}
    for exp, dic in report.items():
        instanciate_delayed(dic)
        new_dic = {k: v for k, v in dic.items() if "other" in k}
        if all(new_dic.values()):
            best = min(new_dic, key=new_dic.get)
            best_dc[" ".join(exp.split("/")[5:])] = ("{:.1f}".format(float(new_dic[best])), best)
            if "/".join(best.split("/")[:-2]) + "/test-other" in dic:
                best_dc["/".join(best.split("/")[:-2]) + "/test-other"] = (
                    "{:.1f}".format(float(dic["/".join(best.split("/")[:-2]) + "/test-other"])),
                    best,
                )
        else:
            best_dc[" ".join(exp.split("/")[5:])] = ("None", "")
    line = []
    for exp, value in best_dc.items():
        line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
    return "\n".join(line)


def build_hubert_distill_report(report: Dict):

    report = copy.deepcopy(report)
    baselines = report.pop("baselines")
    best_baselines = {}
    for exp, dic in baselines.items():
        instanciate_delayed(dic)
        new_dic = {k: v for k, v in dic.items() if "other" in k}
        if all(dic.values()):
            best = min(new_dic, key=new_dic.get)
            best_baselines[" ".join(exp.split("/")[4:])] = (new_dic[best], best)
        else:
            best_baselines[" ".join(exp.split("/")[4:])] = ("None", "")
    best_dc = {}
    for exp, best in best_baselines.items():
        best_dc[exp] = best
    for exp, dic in report.items():
        instanciate_delayed(dic)
        new_dic = {k: v for k, v in dic.items() if "other" in k and "test" not in k}
        if all(new_dic.values()):
            best = min(new_dic, key=new_dic.get)
            best_dc[" ".join(exp.split("/")[5:])] = ("{:.1f}".format(float(new_dic[best])), best)
            if "/".join(best.split("/")[:-2]) + "/test-other" in dic:
                if dic["/".join(best.split("/")[:-2]) + "/test-other"] is not None:
                    best_dc["/".join(best.split("/")[:-2]) + "/test-other"] = (
                        "{:.1f}".format(float(dic["/".join(best.split("/")[:-2]) + "/test-other"])),
                        best,
                    )
                else:
                    best_dc["/".join(best.split("/")[:-2]) + "/test-other"] = ("None", "")
        else:
            best_dc[" ".join(exp.split("/")[5:])] = ("None", "")
    line = []
    # line.append("Small")
    # for exp, value in best_dc.items():
    #     if "128" in exp:
    #         line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
    # best_dc = {exp: value for exp, value in best_dc.items() if "128" not in exp}
    # line.append("")

    exps = [
        "elim_blank",
        "keepsome",
        "sym",
        "mix",
        # "pretrain",
        "elim_blank_prior",
        "kdhyps",
        "trim_blanks",
        "elim_blank num",
        # "long",
        "random",
        "thresh",
    ]
    line.append("Baselines")
    for exp, value in best_dc.items():
        if (
            not any(name in exp.split("_")[-1] for name in exps)
            and not any(exp.endswith(name) for name in exps + ["True", "False"])
            and not ["elim", "blank"] == exp.split("_")[-3:-1]
            and not "trim_blanks" in exp
            and not "test" in exp
        ):
            line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
            if "/".join(value[1].split("/")[:-2]) + "/test-other" in best_dc:
                value_test = best_dc["/".join(value[1].split("/")[:-2]) + "/test-other"]
                line.append(
                    f"{' '.join(value[1].split('.')[2:-2])+ '/test-other'}: {value_test[0]}   {' '.join(value_test[1].split('/')[6:])}"
                )
    best_dc = {
        exp: value
        for exp, value in best_dc.items()
        if (
            any(exp.endswith(name) for name in exps + ["True", "False"])
            or any(name in exp.split("_")[-1] for name in exps + ["True", "False"])
            or ["elim", "blank"] == exp.split("_")[-3:-1]
            or "trim_blanks" in exp
        )
    }
    tmp = copy.deepcopy(best_dc)
    line.append("")
    for name in exps:
        line.append(name)
        for exp, value in best_dc.items():
            if "test" in exp:
                continue
            if exp.endswith(name):
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
            elif name == "keepsome" and "keepsome" in exp.split("_")[-1]:
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
            elif name == "mix" and "mix" in exp.split("_")[-1]:
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
            elif name == "elim_blank num" and ["elim", "blank"] == exp.split("_")[-3:-1]:
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
            elif name == "trim_blanks" and "trim_blanks" in exp:
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
            elif name == "random" and "random" in exp.split("_")[-1]:
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
                if "/".join(value[1].split("/")[:-2]) + "/test-other" in best_dc:
                    value_test = best_dc["/".join(value[1].split("/")[:-2]) + "/test-other"]
                    line.append(
                        f"{' '.join(value[1].split('.')[2:-2]) + '/test-other'}: {value_test[0]}   {' '.join(value_test[1].split('/')[6:])}"
                    )
                    del tmp["/".join(value[1].split("/")[:-2]) + "/test-other"]
            elif name == "thresh" and "thresh" in exp.split("_")[-1]:
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
                if "/".join(value[1].split("/")[:-2]) + "/test-other" in best_dc:
                    value_test = best_dc["/".join(value[1].split("/")[:-2]) + "/test-other"]
                    line.append(
                        f"{' '.join(value[1].split('.')[2:-2]) + '/test-other'}: {value_test[0]}   {' '.join(value_test[1].split('/')[6:])}"
                    )
                    del tmp["/".join(value[1].split("/")[:-2]) + "/test-other"]
        line.append("")
        # best_dc = {
        #     exp: value
        #     for exp, value in best_dc.items()
        #     if not exp.endswith(name)
        #     and not (name == "keepsome" and "keepsome" in exp.split("_")[-1])
        #     and not (name == "mix" and "mix" in exp.split("_")[-1])
        #     and not (name == "elim_blank num" and ["elim", "blank"] == exp.split("_")[-3:-1])
        #     and not (name == "trim_blanks" and "trim_blanks" in exp)
        # }
    # line.append("Warmup")
    # for exp, value in best_dc.items():
    #     if exp.endswith("True") or exp.endswith("False"):
    #         line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
    # line.append("")
    # best_dc = {
    #     exp: value for exp, value in best_dc.items() if not any(exp.endswith(name) for name in ["True", "False"])
    # }
    best_dc = copy.deepcopy(tmp)
    line.append("Testsets")
    for exp, value in best_dc.items():
        if "test" in exp:
            line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
            del tmp[exp]
    best_dc = tmp
    assert len(best_dc) == 0, best_dc
    return "\n".join(line)
