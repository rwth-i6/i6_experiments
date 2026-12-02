# Research plan: when does ASR model combination help?

Recorded 2026-11-02. Execution order revised 2026-12-01.

## Research question and intended contribution

Under which conditions does inference-time combination improve on the strongest
standalone recognizer, and when is its additional computational cost unjustified?

The intended contribution is a controlled empirical study, not a claim that a new
fusion algorithm universally improves ASR. Positive and negative results should
establish the roles of model complementarity, search direction, evaluation
conditions and computational budget.

The main hypothesis now concerns direction. A strong primary can provide a
candidate pool that several different recognizers can improve by rescoring it.
Test whether this gain carries over to one-pass search, what it costs, and whether
a small amount of target-domain calibration improves the deployment decision.
Treat the primary's standalone WER as a candidate predictor of gain. Candidate
coverage, ranking, pruning, and transcription conventions can all affect the
outcome.

The steps below are ordered by expected insight per amount of work, with
dependencies and decision gates determining the more expensive follow-ups.

## 1. Consolidate the existing controlled comparison

**Effort:** low. **Expected insight:** high.

- Finish pending rescoring and prior runs.
- Select configurations using LibriSpeech dev-other and Loquacious dev.short,
  not held-out test performance.
- Retain strong standalone controls, including native beam search; AM-led
  one-pass fusion; and two-pass rescoring for each applicable model pair.
- Record WER, insertions/deletions/substitutions, runtime, memory and exact
  configuration provenance.
- Measure improvement over the better standalone component and report the
  accuracy–runtime trade-off.
- Separate slow historical configurations from operating points meeting
  RTF <1.5. Use the 48 GB GPU queue where appropriate; extra memory alone does
  not establish an acceptable RTF. Keep the 168-hour job limit and no sharding.
- Use paired confidence intervals at the appropriate utterance or recording
  level. Keep scoring, normalization and dataset versions explicit.

**Deliverable:** a reproducible comparison table. Existing test results remain
exploratory; later confirmation must include untouched data.

Implementation started 2026-11-03: `config/controlled_comparison.py` freezes
separate development/evaluation evidence and registers CPU-only selection/audit
reports. After its selection is complete, `config/controlled_evaluation.py`
reuses exact existing results and schedules missing fast-protocol evaluations.
Both export provenance and paired cluster-bootstrap intervals. This step is not
complete until the selected evaluations and their reports have finished. See
the baselines README for the selection rule, clustering and two-stage workflow.

## 2. Measure error complementarity

**Effort:** low; primarily analysis of existing hypotheses.
**Expected insight:** very high.

For every corpus and model pair, distinguish:

- Both models correct.
- Only the AM correct.
- Only Speech-Qwen correct.
- Both wrong, with identical or different errors.
- Errors corrected by fusion and errors newly introduced by fusion.

Calculate a reference-dependent utterance-selection oracle: select the better
standalone hypothesis for each scoring unit. Label it as a diagnostic, never a
deployable system. Include available Cohere outputs before implementing another
search.

**Question:** is there meaningful complementary information to exploit?

**Decision gate:** prioritize model pairs and corpora with substantial oracle
headroom rather than merely different aggregate WERs.

Implementation started 2026-11-03: `config/error_complementarity.py` registers
CPU-only native, fixed beam-control and exact dev-selected panels, including
available Cohere native outputs. It measures scoring-unit and reference-word
overlap, selection-oracle headroom, and fusion-corrected/new errors. It does
not select test winners or launch recognition. The selected-evaluation graph
also registers analysis on its completed outputs. Interpret the diagnostic
oracle as reference-dependent selection, not a lower bound on fusion. See
the baselines README for artifacts and normalization/alignment caveats.

## 3. Diagnose why current fusion misses the available headroom

**Effort:** low–medium. **Expected insight:** very high.

Use completed n-best lists to analyze cases where Speech-Qwen is correct and
fusion is wrong:

1. Is the correct transcription, or a substantially better alternative, present
   in the AM-generated candidate list?
2. If present, why does the combined objective rank it below the selected output?
3. If absent, does adding the standalone Speech-Qwen hypothesis substantially
   improve the candidate-pool oracle?

Separate candidate-generation limitations, score-calibration/ranking limitations,
text-formatting effects and pruning effects. Keep native n-best/one-best score
parity checks enabled.

Adding a Speech-Qwen hypothesis to a pool is initially an oracle diagnostic. A
deployable union-pool system must score every candidate consistently with both
models; do not compare candidates with missing or incomparable score components.

**Decision gate:** determine whether the next priority is changing search
direction or correcting the scoring objective/calibration.

Implementation started 2026-11-04: `config/candidate_ranking.py` (or the combined
`config/research_diagnostics.py`) checks exact fast dev-selected two-pass
settings against cached Speech-Qwen scores. It separates coverage gaps,
ranking gaps, first-pass score effects and word-reward effects. The augmented
oracle has no invented AM score. These CPU-only diagnostics require completed
development selection; they do not launch inference or diagnose online pruning.

## 4. Analyze difficult conditions already present in the data

**Effort:** low–medium. **Expected insight:** high.

Before preparing new datasets, stratify existing results by:

- Utterance duration.
- Independently estimated word frequency.
- Proper names, numbers and other transcription categories where reliably
  identifiable.
- Source/domain, especially the Loquacious sub-splits.

Measure rare-word accuracy together with surrounding ordinary-word errors.
Define frequency bins independently of recognition outputs. Do not pool
overlapping parent datasets and subsets.

**Question:** do modest aggregate gains hide substantial benefits or regressions
under particular conditions?

Treat these findings as exploratory associations, not causal evidence.

Implementation started 2026-11-04: `config/stratified_errors.py` (also included
in `config/research_diagnostics.py`) reuses existing outputs and recorded input
durations. It measures source/duration slices, LibriSpeech-training-frequency
and digit-word accuracy, neighboring common-word errors and paired fusion
corrections/regressions. Proper names are deferred without independent labels.
Grouped recording duration is distinguished from unsegmented model input.
See the baselines README for artifacts and common-reference-grid exclusions.

## 5. Run a controlled noise pilot

**Effort:** medium. **Expected insight:** high.

- Select a fixed development subset.
- Create several reproducible noise levels while preserving content, references
  and segmentation.
- Evaluate both standalone models, the selected fusion configuration and
  rescoring where available.
- Initially hold fusion parameters fixed across noise levels to test robustness,
  rather than condition-specific retuning.

**Question:** does combination become useful as acoustic evidence deteriorates,
and does the answer depend on which model deteriorates faster?

**Decision gate:** expand the noise evaluation only if the pilot reveals an
informative pattern.

## 6. Compare AM-led and Speech-LLM-led search

**Effort:** high. **Expected insight:** very high, particularly if Step 3
implicates candidate generation.

Implement Speech-LLM-led label-synchronous fusion for one existing model pair
first. Compare:

| Condition | Purpose |
| --- | --- |
| Strong standalone AM and Speech-Qwen | Required controls |
| AM-led fusion | Existing asymmetric search |
| Speech-LLM-led fusion | Reverse the asymmetry |
| Single-pool two-pass rescoring | Compare online fusion with rescoring the primary's proposals |
| Union-pool oracle and score audit | Diagnose candidate availability and ranking |

Keep model checkpoints, preprocessing and evaluation fixed. Tune each search on
development data and report its accuracy–runtime frontier. Do not introduce a
new ASR model simultaneously, since that would confound the comparison.

**Question:** does search direction determine whether combination can exploit the
stronger component?

## 7. Pilot natural long-form audio

**Effort:** medium–high. **Expected insight:** high.

Start with a small collection of long recordings, preferably including
representative AppTek material if available and suitable for research use.
Separate two factors:

1. **Segmentation:** fixed common segments versus the long-form processing
   pipeline.
2. **Context:** reset linguistic history versus carry context across segments,
   where supported.

Track WER, deletions, repetitions/hallucinations, runtime and memory as recording
duration grows. Apply explicit output-length limits, retain partial outputs when
limits are reached, and report truncations.

**Question:** does combination benefit from longer context or stabilize
long-form decoding, and are apparent gains actually segmentation effects?

**Decision gate:** establish the controls before scaling to a substantial
long-form evaluation.

AppTek preparation can start now on company servers, independently of the
public GPU queue. Begin native company-dev baselines after a data/scorer smoke
test; choose the expensive search implementation after Step 3, then freeze
company-dev settings before untouched evaluation. See
[APPTEK_HANDOFF.md](APPTEK_HANDOFF.md) for the separate-setup handoff.

## 8. Validate with a stronger additional recognizer

**Effort:** medium for native baselines; high for fusion integration.
**Expected insight:** medium–high.

Establish Parakeet TDT's native baseline and error complementarity first. Analyze
existing Cohere results similarly. Select one for fusion integration based on:

- Complementarity with Speech-Qwen.
- Whether it tests a question not answered by Granite CTC or Parakeet RNN-T.
- Implementation cost.

Do not infer usefulness from an overall leaderboard ranking alone.

**Question:** do the conclusions generalize beyond the original recognizers?

## 9. Consider three-model fusion only with evidence of added information

**Effort:** high. **Expected insight:** uncertain.

Before implementing CTC + RNN-T + Speech-LLM, show that the third model corrects
errors remaining in the best pair. Compare any resulting system against:

- Every constituent standalone model.
- The best two-model combination.
- A simpler selection/rescoring baseline.
- The additional computational cost.

**Decision gate:** skip this extension if the third model contributes little
complementary information.

## 10. Run confirmatory evaluation and decide the paper scope

**Effort:** medium.

- Freeze the hypotheses, configurations and primary metrics before evaluating
  untouched conditions.
- Report positive and negative findings, paired uncertainty and runtime.
- Keep exploratory test-selected results separate from confirmatory evaluation.
- State conclusions only for the tested model families and conditions unless
  additional evidence supports broader generalization.

The final study should answer whether model complementarity, evaluation
conditions and search direction explain when combination is worthwhile—not
merely whether some tuned combination can lower WER.

## Revised execution order — 2026-12-01

The controlled short-form comparison, diagnostics, noise pilot, bidirectional
rescoring, and Urgent24 backfill are complete. Qwen-ASR 1.7B-first two-pass improves
on both standalone constituents in average WER for all five tested auxiliary
models on the seven public Open ASR sets. The best fixed pair, Qwen–Cohere, improves
from 5.705% to 5.286%. The reverse direction beats standalone Qwen on the same
average with Cohere and Fluid. This is a result across the tested pairs and domains.
The expanded pool improves oracle WER but gives higher mean selected WER under
matched union scoring. The main comparison therefore uses one-pass fusion and
single-pool two-pass rescoring. [Research findings](MODEL_COMBINATION_RESEARCH_FINDINGS.md)

1. **Validate Qwen-first one-pass on full development sets.** Start with Granite
   CTC and Parakeet RNN-T on LibriSpeech dev-other and Loquacious dev.short. In the
   128-utterance pilots, at weight 1, Granite averaged 3.143% one-pass versus 3.189%
   two-pass, and Parakeet RNN-T averaged 3.112% in both. Standalone Qwen averaged
   3.710%. All four alignment scorers passed completed-path cost checks. Use a
   small sweep around the stable pilot settings, including weights 0.5 and 1, and
   reuse the completed standalone and frozen single-pool controls on matching
   utterances. Report WER against both constituents, I/D/S, RTF, and output-cap
   hits. Record measured peak memory where available. Treat high-weight TDT
   repetitions as a separate stability issue. Fluid and low-weight TDT remain
   follow-ups after the two stable pairs. [Alignment-fusion pilot][alignment-pilot]
2. **Freeze one setting per pair and run held-out evaluation.** Select on the two
   full development sets and carry the same setting to all seven Open ASR sets.
   Compare Qwen-first one-pass, frozen Qwen-first two-pass, both standalones, and
   the matched reverse direction where available. Use paired per-set differences
   and an equal-weight Open ASR mean. Compare measured RTF and cap behavior at the
   same operating point where possible. Advance a one-pass recipe if it recovers
   the two-pass gain at an acceptable cost or offers a measurable search-time
   advantage for the intended use case. Open ASR has already informed the research
   direction. Use it as held-out evaluation relative to tuning, with fresh data
   reserved for confirmation.
3. **Test a deployment decision rule using saved public scores.** Rehearse the
   recording-disjoint calibration experiment with the frozen Qwen–Cohere menu.
   Compare fixed standalone Qwen, fixed Qwen-first two-pass, calibration-selected
   standalone, and calibration-selected fusion. Use 30 minutes as the primary
   labeling budget and 5, 15, and 60 minutes as secondary budgets where feasible.
   Prespecify the switching margin and runtime budget. A 0.10 WER-point margin is
   the proposed initial value. Measure evaluation WER, RTF, switch success, and
   regret relative to the retrospective best frozen system. Use repeated splits
   to show sensitivity within each domain and report sparse domains separately.
   Freeze the decision rule before a fresh evaluation. If it performs similarly
   to the fixed recipe, report the fixed recipe as the simpler deployment result.
4. **Confirm on AppTek in parallel.** Use untouched short-form data to test
   Qwen beam 8 plus lowercase Cohere scoring at weight 1 against standalone Qwen
   and Qwen plus Granite at 0.1. Use recording-level paired intervals and time
   incremental rescoring separately. The lowercase recipe was chosen after the
   earlier held-out results were inspected. Those measurements inform the recipe,
   and the untouched evaluation assesses its reproducibility. Once the public
   one-pass checks pass, transfer a small frozen Qwen-first one-pass comparison
   if the AppTek stack and runtime budget support it. [AppTek brief](APPTEK_NEXT_TASKS.md)
5. **Draft around the measured directional result.** The short-form paper can
   report the fixed Qwen-first gains, the reverse-direction asymmetry, and the
   ranking limitation from the matched union diagnostic. The full-dev and fresh
   evaluations will determine how far the one-pass and deployment claims can go.
   Natural long-form remains a separate extension. AppTek can validate standalone
   segmentation and scoring in parallel. Broader noise grids and three-model
   fusion remain later extensions.

[alignment-pilot]: ../../../../../../../../output/reports/asr-lm/qwen-acoustic-prefix.md

## November 2026 checkpoint: public batch and corrected analyses complete

The frozen selected public comparison is complete (234 result cells). The live
setup is on `berger_dev`; its 63 corrected CPU analyses have finished, reusing
all 165 GPU jobs from the four active configs. The scorer-API transfer check for
Granite/Speech-Qwen 1.7B matches the selected old-API result exactly on dev-other
under transformers 5.16.1. See the November 14 completion review and migration
validation for the evidence and limits.

At that checkpoint, the next task was to consolidate the public study and compare
it with the incoming AppTek results. The revised execution order above records
the priorities after those comparisons and subsequent experiments.

Consolidation completed 2026-11-16: [public study summary](PUBLIC_STUDY_SUMMARY.md)
and its generated tables record the frozen results, paired intervals, observed
runtime, corrected attribution, candidate diagnostics and frequency slices.
The report-only `config/study_summary.py` reproduces the collection without
recognition jobs. The company-side evaluation subsequently provided the AppTek
transfer results summarized in the findings document.

## Approved independent follow-ups — 2026-11-17

The user approved two public follow-ups while AppTek validates forced scoring:
`config/convention_audit.py` audits existing raw hypotheses and paired error
slices, and `config/noise_pilot.py` schedules a 256-utterance dev-other clean /
20 / 10 dB white-noise pilot for Parakeet, Speech-Qwen 1.7B and their frozen
one-pass combination. No full-suite grid or new tuning is enabled. See
[PUBLIC_PILOTS.md](PUBLIC_PILOTS.md) for controls and the decision checkpoint.

Both follow-ups completed on 2026-11-18. The noise pilot retains a fusion gain
on clean and 10 dB audio, but does not demonstrate a larger benefit under noise;
the stronger standalone is Parakeet at every SNR. The surface audit identifies
Granite contraction-related deficits, while Parakeet failures also occur without
those features. See [pilot review](PUBLIC_PILOT_REVIEW_20261118.md) for evidence,
paired cross-condition intervals and caveats. Keep the noise result as a limited
supplement; the next diagnostic checkpoint is the AppTek forced scorer, not a
larger public noise grid.

The user approved a public contraction-rescoring pilot after the convention
audit. `config/contraction_rescoring.py` compares frozen literal scores with
contracted/expanded/best-of-three LM renderings on both dev corpora for Granite
and Parakeet, using Speech-Qwen 1.7B. AM outputs/costs and original-AM-word rewards
stay fixed. This adds four auxiliary scoring jobs only; see
[CONTRACTION_RESCORING.md](CONTRACTION_RESCORING.md). AppTek noise expansion stays
deferred; the company agent's next checkpoint remains the convention-aware
fixed-hypothesis diagnostic on its two dev sets.

Contraction rescoring completed on 2026-11-19: [review](CONTRACTION_REVIEW_20261119.md).
Best-of-three renderings change WER by at most 0.006 points, with no consistent
benefit across the two dev sets. Literal parity and GPU score gates passed.
Keep literal rescoring as the default; the result does not justify first-pass
multiword contraction rewriting at this stage. The next checkpoint remains the
AppTek full-dev score/search diagnostic, not a larger contraction sweep.

A subsequent cohort breakdown identifies a specific unresolved mismatch:
Granite systematically emits `is` for reference possessive 's. This dominates
its additional errors relative to Speech-Qwen in the ambiguous-contraction
cohort and occurs before fusion. Those forms were excluded from the rescoring
rules, and three inspected n-best pools lack correct possessive outputs. See the
follow-up section of the review. Targeted possessive representation/coverage is
therefore a separate candidate investigation; the negative core-contraction
ablation must not be generalized to it.
