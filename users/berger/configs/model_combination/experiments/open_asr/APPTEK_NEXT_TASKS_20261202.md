# AppTek agent prompt (2026-12-02)

It has been a while since your last contribution. This brief brings you up to date and replaces the [2026-11 brief](APPTEK_NEXT_TASKS.md). Your [handoff of 2026-11-17](../../../../../../../../handoff/README.md) and the later AppTek two-pass comparison (original vs lowercase Cohere rescoring of Speech-Qwen 1.7B beam-8 pools, against Granite rescoring at 0.1) are the most recent AppTek results we have.

As before, keep all AppTek audio, transcripts and per-segment hypotheses on the company side. Share aggregate tables, configs and per-recording counts with hashed IDs only.

## 1. Where the study stands

**The research question has sharpened.** When you already use the strongest current ASR models, how much does fusion still improve over the best standalone model, and under which circumstances?

The public side has finished the bidirectional two-pass study: Speech-Qwen 1.7B with five auxiliary models, in both directions, on seven Open ASR sets. Three new analyses are also done.

**Whether the stronger model leads predicts the gain best.**
- Over 70 pair × direction × set cells, Spearman ρ with relative gain is −0.61 for "stronger model leads", +0.51 for the strength gap between the two models, and only +0.15 for how much the two models disagree.
- With the stronger model generating and a strength gap below 1.25×, 14 of 17 cells are significantly better than the better constituent.
- With the weaker model generating, almost none are, and none at a strength gap of 1.5× or more.

**Your AM-first results fit this rule.** On AppTek data Speech-Qwen is the stronger model on every category. Granite-first and Parakeet-first one-pass fusion improved their own AM everywhere but lost to standalone Speech-Qwen: pooled 10.58 / 10.83 vs 9.37. Qwen-first two-pass is the direction the rule favours on AppTek.

**Per-domain choice beats any fixed recipe.** On the public sets, mean WER over six utterance-scored sets:

| Policy | WER % |
|---|---:|
| Fixed Speech-Qwen 1.7B | 5.71 |
| Fixed Qwen + Cohere two-pass | 5.30 |
| Choose a standalone per domain from 30 min of labeled calibration data | 5.20 |
| Choose from all standalone and fused systems per domain, 30 min of calibration data | 4.91 |
| Same, 5 min of calibration data | 5.05 |

Calibration samples are recording-disjoint, with 200 random splits per set. Even the per-domain best standalone (5.24, chosen with hindsight) is clearly worse than per-domain choice that includes fusion (4.94).

**Several directions are closed:**
- Per-utterance weights: retuned scales, confidence gates, length terms, MBR and learned rerankers all stay at about 5.30.
- Three-model log-linear fusion with global weights: no gain.
- Merged candidate pools: higher selected WER.

The per-utterance "scale oracle" (4.69) turned out to be mostly an artifact of selecting with the reference. With the auxiliary scores shuffled within each list, so they carry no information, it still reaches 5.16.

**Training-data exposure explains the public specialists.** Granite CTC lists AMI, Earnings22, GigaSpeech, SPGISpeech and VoxPopuli as training data. Parakeet TDT v3, and through it Fluid Speech Pro, includes AMI and VoxPopuli audio. Qwen3-ASR and Cohere disclose nothing. See [TRAINING_DATA_EXPOSURE.md](TRAINING_DATA_EXPOSURE.md). No model was trained on AppTek data, which makes AppTek the cleanest test of the rule above. That is now the main reason the AppTek side matters for the paper.

**Next on the public side:** GPU controls (`config/strength_controls.py`).
- Speech-Qwen 0.6B instead of 1.7B in both directions with every auxiliary, to test whether the gain shrinks or moves as the primary gets weaker.
- Qwen 1.7B rescored by Qwen 0.6B and the reverse (same-family second opinion).
- Qwen 1.7B with beam 32 as a compute control.

## 2. First: report the status of the previous brief

Before starting anything new, send a short status of the two tasks from the November brief:
1. The untouched short-form confirmation: Qwen beam 8 + lowercase Cohere at weight 1, against Granite rescoring at 0.1 and standalone Qwen.
2. The long-form baseline and segmentation check.

For each, say whether it was started, its results or blockers, and which data was used. If task 1 is complete, send its tables. If it was not started, do it as part of task A below.

## 3. Tasks, in priority order

### A. Untouched confirmation, extended to test the direction rule (GPU)

On one untouched AppTek short-form evaluation set:
- Prefer the domain most representative of the intended use, with many independent recordings.
- Record the selection, exclusions, normalization and recording grouping before looking at any results.
- If no untouched set exists, report that as a blocker rather than reusing examined material.

Run these frozen systems from one shared Speech-Qwen 1.7B beam-8 pool (generate it once):
1. Standalone Speech-Qwen 1.7B (pool top-1).
2. Qwen-first two-pass with lowercase Cohere at weight **1.0**: the primary system.
3. Qwen-first two-pass with Granite CTC at weight **0.1**.
4. Standalone Cohere Transcribe, which is needed to establish which model is stronger on this domain.
5. Cohere-first two-pass rescored by Speech-Qwen 1.7B, at the public frozen weight **0.3** (initial-capital-period surface). This is the reverse direction, testing whether the weaker model leading loses on AppTek data as well.

Prespecify the comparisons:
- **Primary:** system 2 vs the better of systems 1 and 4.
- **Secondary:** system 2 vs system 3, and system 5 vs the better standalone.

Report WER and I/D/S. Give paired differences with recording-level 95% bootstrap intervals on shared resamples, and changed selections and fallbacks. Measure first-pass RTF and incremental rescoring RTF separately, on the same queue, with model loading reported separately. Include audio hours, recording and segment counts, revisions and job parameters.

### B. Qwen-first two-pass on the full AppTek suite (GPU, cheap if pools exist)

Keep the task-A evaluation set out of this run until task A is reported.

1. Check whether Speech-Qwen 1.7B beam-8 n-best pools with first-pass costs were saved for the suite runs. If yes, reuse them. If not, regenerate them once; the earlier measurement was about RTF 0.13, roughly 66 GPU-hours for 508 h.
2. On all suite sets, apply frozen Qwen-first rescoring with lowercase Cohere at weight 1.0 and with Granite CTC at weight 0.1. These were measured at RTF 0.016 and 0.006. No tuning.
3. Report the same pooled and per-set tables as in your 11-17 handoff, with these two systems next to S, G+S and P+S. Add per-recording counts in the existing `per_recording.tsv` schema.

**Question:** does Qwen-first fusion beat standalone Speech-Qwen on AppTek domains, where the AM-first direction lost everywhere? Our expectation from the public rule is a small gain wherever Cohere is close to Speech-Qwen in strength, and none where Cohere is much weaker. That is why standalone Cohere per set is also needed if it is affordable; otherwise run it on a stratified subset of sets.

### C. Per-domain calibration rehearsal on AppTek (CPU only, existing outputs)

Repeat the public calibration analysis on AppTek per-recording counts. The public implementation is `CalibrationSelectionJob` in `users/berger/model_pipelines/common/fusion_circumstances.py` (berger_dev). Port it or reproduce its rule exactly:

- **Domains:** per category of `pooled_suite.tsv` (callcenter, telephony, IVR, news/entertainment, deluxe, EVDS). Report sparse categories separately.
- **Calibration samples:** whole recordings drawn at random until the labeled audio reaches 5, 15, 30 or 60 minutes. Use real durations; the public side had to approximate them as 150 words per minute. 200 splits per category and budget. Score on the remaining recordings.
- **Menus:**
  - standalones (G, P, S, plus Cohere if available);
  - S or S + Cohere;
  - all systems, including AM-first one-pass and, once task B is done, Qwen-first two-pass.
- **Policies:** keep the default (S, or S + Cohere for fusion menus) unless another menu entry is better on calibration by more than **0.10** WER points. Also report a margin of 0.
- **Report:** evaluation WER, regret relative to the best menu entry on the same evaluation recordings, switch rate, and the 10th and 90th percentiles over splits.

Start with the outputs you already have; that needs no GPU. Rerun after task B to add the Qwen-first systems.

### D. Long-form pilot: continue only if already under way

If the common-segment vs long-form standalone baseline from the November brief is in progress, finish and report it. Otherwise park it. Short-form confirmation of the direction rule and the calibration result are now the priority for the paper.

## 4. What not to do

- No broad tuning grids on AppTek evaluation data. Any tuning uses only the two AppTek dev sets, is frozen first, and is reported as such.
- No per-utterance weight prediction, no three-model fusion, no union pools. These are closed on the public side.
- No further AM-first one-pass variants unless they are needed as menu entries in task C (the existing outputs suffice).

## 5. What to send back

1. The status of the November tasks (section 2).
2. Task A tables with prespecified comparisons, intervals and RTF, plus the data-selection record.
3. Task B pooled and per-set tables, plus `per_recording.tsv` rows for the new systems.
4. Task C calibration tables per category and budget.
5. Any blockers: data availability, missing pools, Cohere licensing or runtime on AppTek hardware, stack differences from the public setup.
