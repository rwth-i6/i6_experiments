"""
Wiring of GreedyErrorBreakdownJob (greedy vs LM error classes, digital vs device) for studies that
collect their search jobs with search_job_collector. Adds one CPU job, no recognition.
"""
from sisyphus import tk

from i6_experiments.users.hilmes.tools.greedy_error_breakdown import GreedyErrorBreakdownJob

from ...data.bpe import get_bpe_bliss_lexicon

BREAKDOWN_JOBS = {}  # alias -> job, read by the local check script


def wire_greedy_breakdown(
    search_jobs, out_name, digital_lm_name, digital_greedy_name, device_prefix, epoch, cycles,
    reference_corpus, lm_scale=0.8, prior_scale=0.5, dataset="dev-other",
    lm_search_name=None, digital_lm_search_name=None,
):
    """
    :param search_jobs: collector filled by eval_model / run_memristor_cycle_eval
    :param out_name: alias and output prefix of the breakdown job
    :param digital_lm_name / digital_greedy_name: training_name of the digital LM / greedy eval_model calls
    :param device_prefix: recog_name_prefix of run_memristor_cycle_eval (incl. "_no_outq" if set)
    :param cycles: number of device cycles (max_runs)
    """
    # lm_search = "search_lm%.1f_prior%.1f" % (lm_scale, prior_scale)  # pre-2026-12-01
    # 2026-12-01: custom search names (lexicon-only pass) for the device / digital "LM" side
    lm_search = lm_search_name or "search_lm%.1f_prior%.1f" % (lm_scale, prior_scale)
    digital_lm_search = digital_lm_search_name or "search_lm%.1f_prior%.1f" % (lm_scale, prior_scale)
    greedy_search = "search_lm0.0_prior0.0"

    def _hyp(name, search):
        return search_jobs[f"{name}/{epoch}/{search}/{dataset}"].out_files["search_out.py"]

    job = GreedyErrorBreakdownJob(
        reference_corpus=reference_corpus,
        lexicon_file=get_bpe_bliss_lexicon(bpe_size=128, add_blank=True, librispeech_key="train-other-960"),
        digital_greedy_hyp=_hyp(digital_greedy_name, greedy_search),
        digital_lm_hyp=_hyp(digital_lm_name, digital_lm_search),
        device_greedy_hyps={f"cycle_{c}": _hyp(f"{device_prefix}/cycle_0_{c}", greedy_search) for c in range(1, cycles + 1)},
        device_lm_hyps={f"cycle_{c}": _hyp(f"{device_prefix}/cycle_0_{c}", lm_search) for c in range(1, cycles + 1)},
    )
    job.add_alias(out_name)
    tk.register_output(f"{out_name}/report.txt", job.out_report)
    tk.register_output(f"{out_name}/stats.json", job.out_stats)
    tk.register_output(f"{out_name}/per_word.csv", job.out_per_word)
    BREAKDOWN_JOBS[out_name] = job
    return job
