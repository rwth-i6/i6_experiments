from functools import partial
import numpy as np
from typing import Any, Dict, List, Optional

from sisyphus import tk

import copy
from i6_core.util import instanciate_delayed

from i6_core.report.report import GenerateReportStringJob, MailJob, _Report_Type


def search_report(report_values):
    """
    This function is called from within the report, so as a running job
    Thus, is allowed to resolve sisyphus values

    Reports for flashlight lexical search with different tuning

    :param training_name: some name to print
    :param tuning_tuples: list of tuples, e.g. [(lm_scale, prior_scale), ...]
    :param tuning_names: list of string with the length of the tuples, giving a description of the parameter
    :param dev_clean_results: dev clean values with length of tuning
    :param dev_other_results:  same as above
    :param best_test_clean: single best test clean result
    :param best_test_other: single best test other result
    :return:
    """
    training_name = report_values["training_name"]
    tuning_tuples = report_values["tuning_tuples"]
    tuning_names = report_values["tuning_names"]
    dev_clean_results = report_values["dev_clean_results"]
    dev_other_results = report_values["dev_other_results"]
    best_test_clean = report_values["best_test_clean"]
    best_test_other = report_values["best_test_other"]

    from i6_core.util import instanciate_delayed

    dev_clean_results = instanciate_delayed(dev_clean_results)
    dev_other_results = instanciate_delayed(dev_other_results)
    tuning_tuples = instanciate_delayed(tuning_tuples)

    best_clean = np.argmin(dev_clean_results)
    best_other = np.argmin(dev_other_results)

    if tuning_tuples is None:
        assert tuning_names is None
        best_param_clean_str = ""
        best_param_other_str = ""
    else:
        assert len(tuning_tuples[0]) == len(tuning_names)
        best_param_clean_str = "Best values clean:\n"
        best_param_other_str = "Best values other:\n"
        for i, name in enumerate(tuning_names):
            best_param_clean_str += f"{name}: {tuning_tuples[best_clean][i]}\n"
            best_param_other_str += f"{name}: {tuning_tuples[best_other][i]}\n"
        best_param_clean_str += "\n"
        best_param_other_str += "\n"

    name_str = training_name + "\n\n"

    final_results_str = f"""
Final results:
dev-clean: {dev_clean_results[best_clean]}
dev-other: {dev_other_results[best_other]}
test-clean: {best_test_clean.get()}
test-clean: {best_test_other.get()}   
"""

    latex_str = f"Latex:\n{dev_clean_results[best_clean]} & {dev_other_results[best_other]} & {best_test_clean.get()} & {best_test_other.get()}\\\\ \n\n"

    return name_str + best_param_clean_str + best_param_other_str + final_results_str + latex_str


def tune_and_evalue_report(
    training_name: str,
    tune_parameters: List[Any],
    tuning_names: List[str],
    tune_values_clean: List[tk.Variable],
    tune_values_other: List[tk.Variable],
    report_values: Dict[str, tk.Variable],
):
    """
    A helper function for the reporting, specifically targeting the tune_and_evalaute_helper for lexical search

    :param training_name: needs to be unique, is used for hash
    :param tune_parameters: list of tuples containing tunable parameters
    :param tuning_names: list of names for each tunable parameter
    :param tune_values_clean: dev-clean WERs, same length as list of tuples
    :param tune_values_other: dev-other WERs,
    :param report_values: report value dict containing "test-clean" and "test-other" entry
    :return:
    """
    report_values = {
        "training_name": training_name,
        "tuning_tuples": tune_parameters,
        "tuning_names": tuning_names,
        "dev_clean_results": tune_values_clean,
        "dev_other_results": tune_values_other,
        "best_test_clean": report_values["test-clean"],
        "best_test_other": report_values["test-other"],
    }
    report = GenerateReportStringJob(
        report_values=report_values, report_template=search_report, compress=False
    ).out_report
    tk.register_output(training_name + "/tune_and_evaluate_report.txt", report)


def baseline_report_format(report: _Report_Type) -> str:
    """
    Example report format for the baseline , extra ls can be set in order to filter out certain results
    :param report:
    :return:
    """
    extra_ls = ["quantize_static"]
    sets = set()
    for recog in report:
        sets.add(recog.split("/")[-1])
    out = [
        (" ".join(recog.split("/")[3:]), str(report[recog]))
        for recog in report
        if not any(extra in recog for extra in extra_ls) and "clean" not in recog
    ]
    out = sorted(out, key=lambda x: float(x[1]))
    best_ls = [out[0]]
    for dataset in sets:
        for extra in extra_ls:
            if extra == "":
                continue
            else:
                out2 = [
                    (" ".join(recog.split("/")[3:]), str(report[recog]))
                    for recog in report
                    if extra in recog and dataset in recog
                ]
                out2 = sorted(out2, key=lambda x: float(x[1]))
                if len(out2) > 0:
                    out.append(("", ""))
                    out.append((dataset + " " + extra, ""))
                    out.extend(out2)
                    best_ls.append(out2[0])
    best_ls = sorted(best_ls, key=lambda x: float(x[1]))
    best_ls += [("Base Results", "")]
    out = best_ls + out
    out.insert(0, ("Best Results", ""))
    return "\n".join([f"{pair[0]}:  {str(pair[1])}" for pair in out])


def generate_report(results, exp_name, report_template=baseline_report_format):
    report = GenerateReportStringJob(report_values=results, report_template=report_template)
    report.add_alias(f"report/report/{exp_name}")
    mail = MailJob(report.out_report, send_contents=True, subject=exp_name)
    mail.add_alias(f"report/mail/{exp_name}")
    tk.register_output("mail/" + exp_name, mail.out_status)


def calc_stat(ls):
    avrg = np.average([float(x[1]) for x in ls])
    min = np.min([float(x[1]) for x in ls])
    max = np.max([float(x[1]) for x in ls])
    median = np.median([float(x[1]) for x in ls])
    std = np.std([float(x[1]) for x in ls])
    ex_str = f"Avrg: {avrg}, Min {min}, Max {max}, Median {median}, Std {std},    ({avrg},{min},{max},{median},{std}) Num Values: {len(ls)}"
    return ex_str


def baseline_report_format(report: _Report_Type) -> str:
    """
    Example report format for the baseline , extra ls can be set in order to filter out certain results
    :param report:
    :return:
    """
    extra_ls = ["quantize_static"]
    sets = set()
    for recog in report:
        sets.add(recog.split("/")[-1])
    out = [
        (" ".join(recog.split("/")[3:]), str(report[recog]))
        for recog in report
        if not any(extra in recog for extra in extra_ls)
    ]
    out = sorted(out, key=lambda x: float(x[1]))
    best_ls = [out[0]]
    if any("cycle" in x[0] for x in best_ls):
        ex_str = calc_stat(out)
        out.insert(0, ("Cycle Statistics: ", ex_str))
    for dataset in sets:
        for extra in extra_ls:
            if extra == "quantize_static":
                tmp = {recog: report[recog] for recog in report if extra in recog and dataset in recog}
                iters = set()
                for recog in tmp:
                    x = recog.split("/")
                    for sub in x:
                        if "samples" in sub:
                            iters.add(sub[len("samples_") :])
                for samples in iters:
                    out2 = [
                        (" ".join(recog.split("/")[3:]), str(report[recog]))
                        for recog in report
                        if f"samples_{samples}/" in recog and dataset in recog
                    ]
                    out2 = sorted(out2, key=lambda x: float(x[1]))
                    if len(out2) > 0:
                        ex_str = calc_stat(out2)
                        out.append(("", ""))
                        out.append((dataset + " " + extra + f"_samples_{samples}", ex_str))
                        # out.extend(out2[:3])
                        # out.extend(out2[-3:])
                        out.extend(out2)
                        best_ls.append(out2[0])
            else:
                out2 = [
                    (" ".join(recog.split("/")[3:]), str(report[recog]))
                    for recog in report
                    if extra in recog and dataset in recog
                ]
                out2 = sorted(out2, key=lambda x: float(x[1]))
                if len(out2) > 0:
                    out.append(("", ""))
                    out.append((dataset + " " + extra, ""))
                    out.extend(out2)
                    best_ls.append(out2[0])
    best_ls = sorted(best_ls, key=lambda x: float(x[1]))
    best_ls += [("Base Results", "")]
    out = best_ls + out
    out.insert(0, ("Best Results", ""))
    return "\n".join([f"{pair[0]}:  {str(pair[1])}" for pair in out])


def generate_report(results, exp_name, report_template=baseline_report_format):
    report = GenerateReportStringJob(report_values=results, report_template=report_template)
    report.add_alias(f"report/report/{exp_name}")
    mail = MailJob(report.out_report, send_contents=True, subject=exp_name)
    mail.add_alias(f"report/mail/{exp_name}")
    tk.register_output("mail/" + exp_name, mail.out_status)


def multi_scale_cycle_report_format(report: _Report_Type) -> str:
    """
    Report template for the multi-scale RASR sweep. Aggregates dev-other WER per
    (lm_scale, prior_scale) combination across the memristor cycles and lists
    mean / std / min / max / n, sorted ascending by mean WER (best first).

    Runs inside GenerateReportStringJob (a running job), so it may resolve sisyphus values.
    """
    import re
    from collections import defaultdict

    report = copy.deepcopy(report)
    instanciate_delayed(report)

    pattern = re.compile(r"search_lm([\d.]+)_prior([\d.]+)")
    groups = defaultdict(list)
    for key, value in report.items():
        if "other" not in key:  # dev-other only
            continue
        if value is None:
            continue
        match = pattern.search(key)
        if match is None:
            continue
        lm, prior = match.group(1), match.group(2)
        try:
            groups[(lm, prior)].append(float(value))
        except (TypeError, ValueError):
            continue

    rows = []
    for (lm, prior), vals in groups.items():
        arr = np.array(vals, dtype="float64")
        rows.append(
            {
                "lm": lm,
                "prior": prior,
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "n": len(vals),
            }
        )
    rows.sort(key=lambda r: r["mean"])

    lines = ["Multi-scale sweep (dev-other), sorted by mean WER (best first):", ""]
    for r in rows:
        lines.append(
            "lm%s/prior%s:  mean %.2f  std %.2f  min %.2f  max %.2f  n %d"
            % (r["lm"], r["prior"], r["mean"], r["std"], r["min"], r["max"], r["n"])
        )
    if not rows:
        lines.append("(no dev-other results found)")
    return "\n".join(lines)


# def build_memristor_base_report(report: Dict):
    # from math import ceil
    #
    # report = copy.deepcopy(report)
    # baselines = report.pop("baselines")
    # best_baselines = {}
    # for exp, dic in baselines.items():
    #     instanciate_delayed(dic)
    #     new_dic = {k: v for k, v in dic.items() if "other" in k}
    #     if all(new_dic.values()):
    #         best = min(new_dic, key=new_dic.get)
    #         best_baselines[exp + "/" + best] = new_dic[best]
    #     else:
    #         best_baselines[exp] = "None"
    # line = []
    # best_dc = {}
    # bits = {1.5, 2, 3, 4, 5, 6, 8}
    # for exp, best in best_baselines.items():
    #     line.append(f"{exp.split('/')[5]}: {best}   {' '.join(exp.split('/')[10:])}")
    # for exp, dic in report.items():
    #     tmp = {}
    #     for bit in bits:
    #         for name in dic:
    #             if f"weight_{bit}" in name or (bit == ceil(bit) and f"weight_{int(bit)}" in name):
    #                 tmp[name] = dic[name]
    #         if all(tmp.values()):
    #             instanciate_delayed(tmp)
    #             best = min(tmp, key=tmp.get)
    #             best_dc[exp + "/" + best] = tmp[best]
    #         else:
    #             best_dc[exp] = "None"
    # for exp, value in best_dc.items():
    #     if isinstance(exp, float):
    #         line.append(f"{exp}: {value}")
    #     else:
    #         line.append(f"{' '.join(exp.split('/')[9:12])}: {value}   {' '.join(exp.split('/')[12:])}")
    # return "\n".join(line)

def build_qat_report(report: Dict):
    import numpy as np

    exps = ["combined", "fixed", "bal", "posadc", "learnpos", "keep_encs", "nolinpos", "greedy", "cycle", "smaller"]
    report = copy.deepcopy(report)
    best_dc = {}
    w_bits = [8, 7, 6, 5, 4, 3, 2, 1.5]
    a_bits = [8, 7, 6, 5, 4, 3, 2, 1.5]
    for exp, dic in report.items():
        if dic == "Diverged":
            best_dc[" ".join(exp.split("/")[3:])] = ("Diverged", "")
            continue
        instanciate_delayed(dic)
        new_dic = {k: v for k, v in dic.items() if "other" in k}
        if all(new_dic.values()):
            if len(new_dic) == 0:
                print(exp)
                assert False
            best = min(new_dic, key=new_dic.get)
            if "cycle" in exp:
                mean = np.round(np.mean(list(new_dic.values())), decimals=2)
                mini = np.min(list(new_dic.values()))
                maxi = np.max(list(new_dic.values()))
                std = np.round(np.std(list(new_dic.values())), decimals=4)
                ln = len(new_dic.values())
                best_dc[" ".join(exp.split("/")[3:])] = (
                    "{:.1f}".format(mean),
                    best + f"/{mean=} {std=} min: {'{:.1f}'.format(mini)} max: {'{:.1f}'.format(maxi)} runs: {ln}    " + "{:.1f} $\pm$ {:.2f} & [{:.1f}, {:.1f}]".format(mean, std, mini, maxi),
                )
            else:
                best_dc[" ".join(exp.split("/")[3:])] = ("{:.1f}".format(float(new_dic[best])), best)
        else:
            best_dc[" ".join(exp.split("/")[3:])] = ("None", "")
    line = []
    tmp = copy.deepcopy(best_dc)
    for exp, value in best_dc.items():
        if "baseline" in exp:
            line.append(
                f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[5:6] + value[1].split('/')[9:])}")
            del tmp[exp]
    best_dc = tmp
    tmp = copy.deepcopy(best_dc)
    for a_bit in a_bits:

        for w_bit in w_bits:
            best_dc = tmp
            tmp = copy.deepcopy(best_dc)
            first = False
            for exp, value in best_dc.items():
                if any(x in exp for x in exps):
                    continue
                if f"{w_bit}_{a_bit}" not in exp and f"w{w_bit}_a{a_bit}" not in exp:
                    continue
                if first == False:
                    line.append(f"Weight:{w_bit} Activation: {a_bit}")
                    first = True
                line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[6:])}")
                del tmp[exp]
            if first == True:
                line.append("")
    tmp = best_dc
    for x in exps:
        first = True
        best_dc = copy.deepcopy(tmp)
        if x == "noise":
            w_bits = set()
            a_bits = set()
            starts = set()
            devs = set()
            dropouts = set()
            for exp in best_dc:
                if "noise" in exp:
                    pref = "_".join(exp.split("_")[:3])
                    w_bits.add(exp.split("_")[3])
                    a_bits.add(exp.split("_")[4])
                    starts.add(exp.split("_")[5][len("noise"):])
                    devs.add(exp.split("_")[6])
                    dropouts.add(exp.split("_")[7].split(" ")[0][len("drop"):])
            if all(len(x) == 0 for x in [w_bits, a_bits, starts, devs, dropouts]):
                continue
            line.append(x)
            line.append("Weight B".ljust(10) + "Start".ljust(10) + "Dropout".ljust(10) + "Deviation".ljust(10) + "No Noise".ljust(10) + "Noise".ljust(10) + "Memristor".ljust(10))
            for w_bit in sorted(w_bits, reverse=True):
                for a_bit in sorted(a_bits, reverse=True):
                    for start in sorted(starts):
                        for dev in sorted(devs):
                            for dropout in sorted(dropouts):
                                if pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" without_noise" in best_dc:
                                    no_noise = best_dc[pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" without_noise"]
                                    del tmp[pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" without_noise"]
                                else:
                                    no_noise = "NaN"
                                if pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" with_noise" in best_dc:
                                    noise = best_dc[pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" with_noise"]
                                    del tmp[pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" with_noise"]
                                else:
                                    noise = "NaN"
                                if pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" cycle_combined" in best_dc:
                                    cycle = best_dc[pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" cycle_combined"]
                                    del tmp[pref+"_"+w_bit+"_"+a_bit+"_noise"+start+"_"+dev+"_drop"+dropout+" cycle_combined"]
                                else:
                                    cycle = "NaN"
                                if all(x == "NaN" for x in [no_noise, noise, cycle]):
                                    continue
                                line.append(f"{str(w_bit).ljust(10)}{str(start).ljust(10)}{str(dropout).ljust(10)}{str(dev).ljust(10)}{no_noise[0].ljust(10)}{noise[0].ljust(10)}{cycle[0].ljust(10)}{' '.join(cycle[1].split(' ')[1:]).ljust(25)} {' ' if len(cycle[1]) <= 1 else cycle[1].split('/')[-2]}")
            line.append("")
        elif x == "correction":
            w_bits = set()
            a_bits = set()
            cycles = set()
            devs = set()
            tests = set()
            for exp in best_dc:
                if "correction_" in exp and not "correction_baseline" in exp:
                    pref = "_".join(exp.split("_")[:3])
                    w_bits.add(exp.split("_")[3])
                    a_bits.add(exp.split("_")[4])
                    cycles.add(exp.split("_")[6])
                    devs.add(exp.split("_")[8][:-len(" cycle")])
                    tests.add(exp.split("_")[7])
            if all(len(x) == 0 for x in [w_bits, a_bits, cycles, devs, tests]):
                continue
            line.append(x)
            line.append("Weight B".ljust(10) + "Cycles".ljust(10) + "Test Val".ljust(10) + "Deviation".ljust(10) + "Correction".ljust(10))
            for w_bit in sorted(w_bits, reverse=True):
                for a_bit in sorted(a_bits, reverse=True):
                    line.append(f"{w_bit.ljust(10)}Baseline: {best_dc[pref + '_' + w_bit + '_' + a_bit + '_correction_baseline'][0]}")
                    line.append(
                        f"{w_bit.ljust(10)}No Correction:      {best_dc[pref + '_' + w_bit + '_' + a_bit + '_no_correction cycle_combined'][0]} {' '.join(best_dc[pref + '_' + w_bit + '_' + a_bit + '_no_correction cycle_combined'][1].split(' ')[1:])} {best_dc[pref + '_' + w_bit + '_' + a_bit + '_no_correction cycle_combined'][1].split('/')[-2]}")
                    del tmp[pref + '_' + w_bit + '_' + a_bit + '_correction_baseline']
                    del tmp[pref + '_' + w_bit + '_' + a_bit + '_no_correction cycle_combined']
                    for cycle in sorted(cycles):
                        for dev in sorted(devs):
                            for test_v in sorted(tests):
                                if pref+"_"+w_bit+"_"+a_bit+"_correction_"+cycle+"_"+test_v+"_"+dev+" cycle_combined" in best_dc:
                                    mem = best_dc[pref+"_"+w_bit+"_"+a_bit+"_correction_"+cycle+"_"+test_v+"_"+dev+" cycle_combined"]
                                    del tmp[pref+"_"+w_bit+"_"+a_bit+"_correction_"+cycle+"_"+test_v+"_"+dev+" cycle_combined"]
                                else:
                                    continue
                                line.append(f"{str(w_bit).ljust(10)}{str(cycle).ljust(10)}{str(test_v).ljust(10)}{str(dev).ljust(10)}{mem[0].ljust(10)}{' '.join(mem[1].split(' ')[1:])} {' ' if len(mem[1]) <= 1 else mem[1].split('/')[-2].ljust(25)}")
            line.append("")
        else:
            for exp, value in best_dc.items():
                if x in exp:
                    if first is True:
                        line.append(x)
                        line.append("")
                        first = False
                    line.append(f"{' '.join(exp.split('.')[2:])}: {value[0]}   {' '.join(value[1].split('/')[5:6] + value[1].split('/')[9:])}")
                    del tmp[exp]
        if first is False:
            line.append("")
    assert len(tmp) == 0, tmp
    return "\n".join(line)


def build_qat_report_v2(report: Dict, pruning_info: Optional[Dict] = None, device_info: Optional[Dict] = None,
                        energy_info: Optional[Dict] = None) -> str:
    """Cleaned-up version of build_qat_report for LibriSpeech experiments.

    Groups experiments by type, aggregates seeds into columns, and shows
    cycle statistics with relative deviation vs. the no-hardware baseline.
    Works with all 7 call sites across ctc_bpe/memristor.py and ctc_phon/memristor.py.

    :param pruning_info: optional {training_name: pruning percent variable}; if given,
        the QAT tables get an extra prune% column (output unchanged when None)
    :param device_info: optional {training_name: (num_crossbars var, num_resistances var)};
        if given, the QAT tables get extra xbars/cells columns (output unchanged when None)
    :param energy_info: optional {energy eval name: tk.Path to energy_summary.json};
        if given, an own "Energy (fast path)" table is appended (rows with unfinished
        jobs render as dashes; output unchanged when None)
    """
    import re

    report = copy.deepcopy(report)

    TYPE_KEYWORDS = [
        "greedy", "bitflip", "finetune", "posadc", "keep_encs", "nolinpos", "learnpos", "quantout",
        "pertensor", "batched", "combined", "fixed", "bal",
        "ideal_correct", "ideal", "adc", "correction", "noise", "frontend",
    ]

    # ── filter helper: LibriSpeech evaluates on dev-other ────────────────────

    def other_vals(dic: Dict) -> Dict:
        return {k: v for k, v in dic.items() if "other" in k}

    # ── token extraction (same logic as loquacious, adapted for LBS paths) ───

    def exp_tokens(exp: str) -> frozenset:
        last = exp.split("/")[-1]
        # cycle keys end with /cycle_N — grab the module component instead
        part = exp.split("/")[-2] if last.startswith("cycle") else last
        tokens = set()
        for pattern, fmt in [
            (r"seed_(\d+)", "seed_{}"),
            (r"(\d+)eps", "{}eps"),
            (r"(\d+)dim", "{}dim"),
            (r"(\d+)lay", "{}lay"),
        ]:
            m = re.search(pattern, part)
            if m:
                tokens.add(fmt.format(m.group(1)))
        m = re.search(r"w([\dx_]+)_a(\d+)", part)
        if m:
            tokens.update({f"w{m.group(1)}", f"a{m.group(2)}"})
        else:
            m = re.search(r"_(\d+)_(\d+)(?:_pertensor|_ideal|_seed|_adc|_no_correction|_correction)", part)
            if m:
                tokens.update({f"w{m.group(1)}", f"a{m.group(2)}"})
        for mod in ("pertensor", "batched", "nolinpos", "learnpos", "ideal_correct", "greedy", "quantout", "keep_encs"):
            if mod in part:
                tokens.add(mod)
        # cycle keys like cycle_0_greedy: pick up modifiers from the last component too
        if last.startswith("cycle") and last != part:
            for mod in ("greedy",):
                if mod in last:
                    tokens.add(mod)
        if "ideal" in part and "ideal_correct" not in part:
            tokens.add("ideal")
        return frozenset(tokens)

    def _exp_prefix(exp: str) -> str:
        """Parent directory of the module, consistent for both /cycle_N and _cycle suffix forms."""
        last = exp.split("/")[-1]
        if last.startswith("cycle"):
            return exp.rsplit("/", 2)[0]
        return exp.rsplit("/", 1)[0]

    # ── no-hw pre-pass ────────────────────────────────────────────────────────

    non_mem_wers: Dict = {}
    for exp, dic in report.items():
        if "cycle" in exp:
            continue
        if isinstance(dic, str):
            continue
        tokens = exp_tokens(exp)
        if not tokens:
            continue
        instanciate_delayed(dic)
        filtered = other_vals(dic)
        vals = [v for v in filtered.values() if v is not None]
        if not vals:
            continue
        try:
            key = (_exp_prefix(exp), tokens)
            non_mem_wers.setdefault(key, float(min(vals)))
        except (TypeError, ValueError):
            pass

    HW_ONLY_TOKENS = frozenset({"ideal", "ideal_correct"})

    def find_non_mem(prefix: str, tokens: frozenset):
        lookup = tokens - HW_ONLY_TOKENS
        candidates = [(t, w) for (p, t), w in non_mem_wers.items()
                      if p == prefix and lookup.issubset(t)]
        return min(candidates, key=lambda x: len(x[0]))[1] if candidates else None

    # ── build summary dict ────────────────────────────────────────────────────

    def shorten(exp: str) -> str:
        return " ".join(exp.split("/")[3:])

    prune_pct: Dict[str, str] = {}
    if pruning_info is not None:
        for k, v in instanciate_delayed(copy.deepcopy(pruning_info)).items():
            try:
                prune_pct[shorten(k)] = "{:.1f}".format(float(v))
            except (TypeError, ValueError):
                prune_pct[shorten(k)] = "—"

    def _human(n: int) -> str:
        for factor, unit in [(1e9, "G"), (1e6, "M"), (1e3, "k")]:
            if n >= factor:
                return "{:.3g}{}".format(n / factor, unit)
        return str(n)

    device_cols: Dict[str, tuple] = {}
    if device_info is not None:
        for k, v in device_info.items():
            # resolve per entry: unfinished Variables raise VariableNotSet and the
            # report must still render before the stats job finished
            try:
                xbars, cells = instanciate_delayed(copy.deepcopy(v))
                device_cols[shorten(k)] = ("{:,}".format(int(xbars)), _human(int(cells)))
            except Exception:
                device_cols[shorten(k)] = ("—", "—")

    def _parse_scales(key: str) -> str:
        m = re.search(r"search_lm([\d.]+)_prior([\d.]+)", key)
        return f"lm{m.group(1)}/p{m.group(2)}" if m else "—"

    summary: Dict[str, tuple] = {}
    cycle_raw: Dict[str, Dict] = {}
    scales_info: Dict[str, str] = {}

    for exp, dic in report.items():
        short = shorten(exp)
        if isinstance(dic, str):
            summary[short] = (dic[:3].lower(), "")
            continue
        instanciate_delayed(dic)
        filtered = other_vals(dic)
        if not filtered:
            summary[short] = ("rng", "")
            continue
        if "cycle" in exp:
            if not all(filtered.values()):
                summary[short] = ("rng", "")
                continue
            # multi-scale sweep (several lm/prior combos per cycle): statistics of the combo with the best
            # mean, plus the mean at lm0.8/p0.5, the fixed point of the single-scale rows (2026-10-05)
            by_scale: Dict[str, Dict] = {}
            for _k, _v in filtered.items():
                by_scale.setdefault(_parse_scales(_k), {})[_k] = _v
            fixed_mean = None
            if len(by_scale) > 1:
                best_scale = min(by_scale, key=lambda sc: float(np.mean(list(by_scale[sc].values()))))
                if "lm0.8/p0.5" in by_scale:
                    fixed_mean = float(np.round(np.mean(list(by_scale["lm0.8/p0.5"].values())), decimals=1))
                filtered = by_scale[best_scale]
            vals = list(filtered.values())
            mean = float(np.round(np.mean(vals), decimals=1))
            std = float(np.round(np.std(vals), decimals=4))
            mini, maxi = float(np.min(vals)), float(np.max(vals))
            best = min(filtered, key=filtered.get)
            bline = find_non_mem(_exp_prefix(exp), exp_tokens(exp))
            rel = (mean - bline) / bline * 100 if (bline and bline > 0) else None
            rel_str = "" if rel is None else " ({:+.1f}% vs no-hw [{:.1f}])".format(rel, bline)
            wer_str = "{:.1f} \u00b1 {:.2f} [{:.1f},{:.1f}] n={}{}".format(
                mean, std, mini, maxi, len(vals), rel_str)
            detail = "best={} mean={:.2f} std={:.4f} min={:.1f} max={:.1f} n={}".format(
                best, mean, std, mini, maxi, len(vals))
            summary[short] = (wer_str, detail)
            cycle_raw[short] = {"mean": mean, "std": std, "min": mini, "max": maxi, "n": len(vals), "rel": rel, "bline": bline, "scales": _parse_scales(best), "fixed": fixed_mean}
        else:
            def _ckpt_min(d, tag):
                if tag == "best4":
                    group = {k: v for k, v in d.items() if "/best4" in k}
                elif tag == "best":
                    group = {k: v for k, v in d.items() if "/best" in k and "/best4" not in k}
                else:
                    group = {k: v for k, v in d.items() if "/best" not in k}
                if not group:
                    return "—"
                if not all(group.values()):
                    return "rng"
                return "{:.1f}".format(float(min(group.values())))
            has_best = any("/best" in k for k in filtered)
            if has_best:
                parts = [_ckpt_min(filtered, t) for t in ("last", "best", "best4")]
                summary[short] = ("/".join(parts), "")
            else:
                summary[short] = (_ckpt_min(filtered, "last"), "")
            if all(filtered.values()):
                scales_info[short] = _parse_scales(min(filtered, key=filtered.get))

    # ── classification helpers ────────────────────────────────────────────────

    def exp_label(exp_short: str) -> str:
        return " ".join(exp_short.split(".")[2:]).strip("_")

    def get_type(exp_short: str) -> str:
        for kw in TYPE_KEYWORDS:
            if kw in exp_short:
                return kw
        return "standard"

    def group_by_type(exps_dict: Dict) -> Dict[str, Dict]:
        groups: Dict[str, Dict] = {}
        for k, v in exps_dict.items():
            groups.setdefault(get_type(k), {})[k] = v
        return groups

    baseline_exps = {k: v for k, v in summary.items() if "baseline" in k and not k.endswith("_greedy")}
    cycle_exps = {k: v for k, v in summary.items() if "cycle" in k}
    qat_exps = {k: v for k, v in summary.items()
                if k not in baseline_exps and k not in cycle_exps and not k.endswith("_greedy")}

    # ── table helpers ─────────────────────────────────────────────────────────

    def _two_row_table(header2: List[str], data_rows: List[List[str]],
                       split_spans: List[tuple], double_after=None) -> List[str]:
        """Render a table with a two-row header.

        split_spans: list of (split_name, start_col, n_cols) describing how
        the first header row spans columns (1-indexed, after Experiment col).
        double_after: set of 0-based column indices after which to use || separator.
        """
        double_after = set(double_after or [])
        all_rows = [header2] + data_rows
        widths = [max(len(str(r[i])) for r in all_rows) for i in range(len(header2))]

        def col_sep(i):
            return " || " if i in double_after else " | "

        def dash_sep(i):
            return "-++-" if i in double_after else "-+-"

        sep_parts = ["-" * widths[0]]
        for i in range(len(widths) - 1):
            sep_parts.append(dash_sep(i))
            sep_parts.append("-" * widths[i + 1])
        sep = "".join(sep_parts)

        def fmt(row: List[str]) -> str:
            result = str(row[0]).ljust(widths[0])
            for i in range(len(row) - 1):
                result += col_sep(i) + str(row[i + 1]).ljust(widths[i + 1])
            return result

        header1_parts = [" " * widths[0]]
        for split_name, start, n_cols in split_spans:
            span = sum(widths[start + j] for j in range(n_cols))
            for j in range(n_cols - 1):
                span += len(col_sep(start + j))
            header1_parts.append(split_name.center(span))
        header1 = col_sep(0).join(header1_parts)

        return [header1, fmt(header2), sep] + [fmt(r) for r in data_rows]

    def qat_table(exps_dict: Dict) -> List[str]:
        seed_groups: Dict[str, List[str]] = {}
        for e in exps_dict:
            base = re.sub(r"_seed_\d+", "", e)
            seed_groups.setdefault(base, []).append(e)
        MAX_SEEDS = 3
        COLS_PER_SEED = 3
        data_rows = []
        for base, exps_list in seed_groups.items():
            seed_map = {}
            for e in exps_list:
                m = re.search(r"_seed_(\d+)", e)
                idx = int(m.group(1)) if m else 0
                seed_map[idx] = e
            row = [exp_label(base)]
            for i in range(MAX_SEEDS):
                e = seed_map.get(i)
                row.append(summary.get(e, ("—", ""))[0] if e else "—")
                row.append(scales_info.get(e, "—") if e else "—")
                greedy_e = (e + "_greedy") if e else None
                row.append(summary.get(greedy_e, ("—", ""))[0] if greedy_e else "—")
            first_e = seed_map.get(0, next(iter(seed_map.values()), None))
            if pruning_info is not None:
                row.append(prune_pct.get(first_e, "—") if first_e else "—")
            if device_info is not None:
                row.extend(device_cols.get(first_e, ("—", "—")) if first_e else ("—", "—"))
            data_rows.append(row)
        header2 = ["Experiment"] + [c for i in range(MAX_SEEDS) for c in (f"s{i}", "scales", "greedy")]
        split_spans = [("dev-other", 1, MAX_SEEDS * COLS_PER_SEED)]
        # || after the last col of each seed group except the final one
        double_after = [COLS_PER_SEED * (i + 1) for i in range(MAX_SEEDS - 1)]
        if pruning_info is not None:
            header2.append("prune%")
            split_spans.append(("", 1 + MAX_SEEDS * COLS_PER_SEED, 1))
            double_after.append(MAX_SEEDS * COLS_PER_SEED)
        if device_info is not None:
            base = 1 + MAX_SEEDS * COLS_PER_SEED + (1 if pruning_info is not None else 0)
            header2.extend(["xbars", "cells"])
            split_spans.append(("devices", base, 2))
            double_after.append(base - 1)
        return _two_row_table(header2, data_rows, split_spans, double_after=double_after)

    def noise_table(exps_dict: Dict) -> List[str]:
        """Like qat_table, but replaces the seed 0/1/2 columns with without_noise/with_noise."""
        conds = ["without_noise", "with_noise"]
        COLS_PER_COND = 3
        groups: Dict[str, Dict[str, str]] = {}
        for e in exps_dict:
            m = re.search(r"(with_noise|without_noise)$", e)
            cond = m.group(1) if m else None
            base = re.sub(r"_seed_\d+", "", e)
            base = re.sub(r"\s*(with_noise|without_noise)$", "", base)
            groups.setdefault(base, {})[cond] = e
        data_rows = []
        for cond_map in groups.values():
            # plain entries (no suffix) are noise-free by construction: show them in
            # the without_noise column unless an explicit without_noise eval exists
            if None in cond_map and "without_noise" not in cond_map:
                cond_map["without_noise"] = cond_map.pop(None)
        for base, cond_map in groups.items():
            row = [exp_label(base)]
            for cond in conds:
                e = cond_map.get(cond)
                row.append(summary.get(e, ("—", ""))[0] if e else "—")
                row.append(scales_info.get(e, "—") if e else "—")
                greedy_e = (e + "_greedy") if e else None
                row.append(summary.get(greedy_e, ("—", ""))[0] if greedy_e else "—")
            data_rows.append(row)
        header2 = ["Experiment"] + [c for cond in conds for c in (cond, "scales", "greedy")]
        split_spans = [("dev-other", 1, len(conds) * COLS_PER_COND)]
        double_after = [COLS_PER_COND * (i + 1) for i in range(len(conds) - 1)]
        return _two_row_table(header2, data_rows, split_spans, double_after=double_after)

    def cycle_table(exps_dict: Dict) -> List[str]:
        has_rel = any(cycle_raw.get(e, {}).get("rel") is not None for e in exps_dict)
        # sub_cols = ["mean", "±std"] + (["rel%"] if has_rel else []) + ["min", "max", "n", "scales"]
        has_fixed = any(cycle_raw.get(e, {}).get("fixed") is not None for e in exps_dict)
        sub_cols = (["mean", "±std"] + (["rel%"] if has_rel else []) + ["min", "max", "n", "scales"]
                    + (["lm0.8/p0.5"] if has_fixed else []))
        n_sub = len(sub_cols)

        def raw_cells(e: str) -> List[str]:
            r = cycle_raw.get(e)
            if not r:
                return ["—"] * n_sub
            cells = ["{:.1f}".format(r["mean"]), "{:.2f}".format(r["std"])]
            if has_rel:
                cells.append("{:+.1f} ({:.1f})".format(r["rel"], r["bline"])
                             if r.get("rel") is not None else "—")
            cells += ["{:.1f}".format(r["min"]), "{:.1f}".format(r["max"]), str(r["n"]), r.get("scales", "—")]
            if has_fixed:
                cells.append("{:.1f}".format(r["fixed"]) if r.get("fixed") is not None else "—")
            return cells

        data_rows = [[exp_label(e)] + raw_cells(e) for e in exps_dict]
        header2 = ["Experiment"] + sub_cols
        return _two_row_table(header2, data_rows, [("dev-other", 1, n_sub)])

    # ── render ────────────────────────────────────────────────────────────────

    lines: List[str] = []

    def render_section(title: str, exps_dict: Dict, table_fn) -> None:
        if not exps_dict:
            return
        lines.append(title)
        lines.append("=" * len(title))
        if table_fn is qat_table:
            lines.append("(WER cells: last epoch / best / best4)")
        groups = group_by_type(exps_dict)
        for gtype, entries in groups.items():
            if len(groups) > 1:
                lines.append("")
                lines.append(f"  -- {gtype} --")
                lines.append("")
            if table_fn is qat_table and gtype == "noise":
                lines.extend(noise_table(entries))
            else:
                lines.extend(table_fn(entries))
        lines.append("")

    render_section("Baseline", baseline_exps, qat_table)
    render_section("QAT (no hardware)", qat_exps, qat_table)
    render_section("Memristor (hardware cycles)", cycle_exps, cycle_table)

    if energy_info:
        import json
        import os

        def _energy_row(name: str, path) -> List[str]:
            try:
                p = path.get_path() if hasattr(path, "get_path") else str(path)
                if not os.path.exists(p):
                    raise FileNotFoundError(p)
                with open(p) as f:
                    s = json.load(f)
                ct, dv, plm = s["current_totals"], s["devices"], s.get("per_layer_matrix", {})
                # peak tracking is off in detail="summary" runs -> report the global
                # max bitline current and total ADC saturation count instead
                max_bl = max((e.get("max_bitline_current", 0.0) for e in plm.values()), default=0.0)
                sat = sum(e.get("sat_count", 0) for e in plm.values())
                # active arrays / *_active sums / DAC input stats only exist in newer runs
                active = dv.get("active_arrays")
                arrays = "{}/{}".format(_human(int(active)), _human(int(dv["num_arrays"]))) if active is not None else "—"
                iv_active = "{:.4g}".format(ct["sum_abs_iv_active"]) if "sum_abs_iv_active" in ct else "—"
                inp = s.get("inputs") or {}
                zero_in = "{:.1f}".format(100 * inp["zero_fraction"]) if "zero_fraction" in inp else "—"
                return [
                    name,
                    _human(int(dv["conducting"])),
                    _human(int(dv["allocated"])),
                    arrays,
                    "{:.4g}".format(ct["sum_abs_iv"]),
                    iv_active,
                    "{:.4g}".format(ct["charge_proxy_sum_abs"]),
                    "{:.4g}".format(ct["sum_abs_percell"]),
                    "{:.3g}".format(max_bl),
                    _human(sat),
                    zero_in,
                    str(s.get("num_batches", "—")),
                ]
            except Exception:
                return [name] + ["—"] * 11

        header2 = ["Experiment", "conduct", "alloc", "arr act/all", "Σ|I·V|", "Σ|I·V| act", "Σ|I| col",
                   "Σ|I| cell", "maxI_bl[A]", "sat", "0-in %", "batches"]
        data_rows = [_energy_row(shorten(k), v) for k, v in sorted(energy_info.items())]
        title = "Energy (fast path, fixed scales, dev-other)"
        lines.append(title)
        lines.append("=" * len(title))
        lines.append("(devices | run totals over all batches; comparable only within the same dataset/batching; "
                     "act = without all-HRS arrays, 0-in = zero DAC inputs)")
        lines.extend(_two_row_table(
            header2, data_rows,
            [("devices", 1, 3), ("currents", 4, 4), ("", 8, 4)],
            double_after=[3, 7],
        ))
        lines.append("")

    return "\n".join(lines)
