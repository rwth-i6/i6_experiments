# Research findings on ASR model combination

Status as of 2026-12-01. This document follows the ten steps in the [research plan](MODEL_COMBINATION_RESEARCH_PLAN.md).

Fusion can improve on strong standalone recognizers, and the outcome depends on the model pair, which model generates hypotheses, and the evaluation domain. **One-pass fusion and single-pool two-pass rescoring are the main methods to carry forward.** The union experiments are useful evidence about candidate availability and ranking. Natural long-form decoding and fresh confirmation of AppTek’s lowercase Cohere rescoring rule are the open experimental checkpoints.

All WER changes below are absolute percentage points unless marked relative. Public Open ASR means give equal weight to the named test sets. The current suite has seven sets. Six-set means in the earlier experiments cover AMI, Earnings22, GigaSpeech, SPGISpeech, Monsoon, and VoxPopuli. AppTek pooled WERs aggregate a separate population. Loquacious source subsets overlap the parent test set and are reported separately. The measured runtimes come from different job types and hardware, with timing scopes specified in the linked reports.

The Urgent24 backfill extended the frozen controlled and possessive experiments to all seven sets. The [generated seven-set report][seven-set] gives every configuration and the Urgent24 scoring details.

## Overall Open ASR WER

The six-set column uses the original common test sets for every row. The seven-set column adds Urgent24. Compare systems within the same column. Repeated standalone models use the decoding recipe named in the Method column.

| Primary           | Auxiliary         | Method     | Six-set mean WER % | Urgent24 WER % | Seven-set mean WER % |
| ----------------- | ----------------- | ---------- | -----------------: | -------------: | -------------------: |
| Parakeet TDT v3   | Speech Qwen 1.7B  | Two-pass   |              8.058 |         16.722 |                9.296 |
| Parakeet RNN-T    | Text Qwen 1.7B    | One-pass   |              7.219 |         17.079 |                8.628 |
| Parakeet RNN-T    | —                 | Standalone |              6.870 |         16.378 |                8.229 |
| Parakeet RNN-T    | Speech Qwen 1.7B  | Two-pass   |              6.201 |         16.561 |                7.681 |
| Parakeet RNN-T    | Speech Qwen 0.6B  | Two-pass   |              6.037 |         15.919 |                7.449 |
| Granite CTC       | Text Qwen 1.7B    | Two-pass   |              5.918 |         10.644 |                6.593 |
| Granite CTC       | —                 | Standalone |              5.853 |         10.256 |                6.482 |
| Parakeet RNN-T    | Speech Qwen 1.7B  | One-pass   |              5.774 |         14.768 |                7.059 |
| Granite CTC       | Text Qwen 1.7B    | One-pass   |              5.773 |         10.007 |                6.378 |
| Parakeet RNN-T    | Speech Qwen 1.7B  | Two-pass   |              5.730 |         14.056 |                6.919 |
| Cohere Transcribe | —                 | Standalone |              5.371 |          9.554 |                5.969 |
| Granite CTC       | Speech Qwen 1.7B  | One-pass   |              5.222 |          9.340 |                5.811 |
| Granite CTC       | Speech Qwen 1.7B  | Two-pass   |              5.131 |          9.118 |                5.701 |
| Speech Qwen 1.7B  | —                 | Standalone |              5.026 |          9.794 |                5.707 |
| Cohere Transcribe | Speech Qwen 1.7B  | One-pass   |              4.962 |          8.973 |                5.535 |
| Speech Qwen 1.7B  | Parakeet RNN-T    | Two-pass   |              4.949 |          9.605 |                5.614 |
| Cohere Transcribe | Speech Qwen 1.7B  | Two-pass   |              4.875 |          9.376 |                5.518 |
| Speech Qwen 1.7B  | Granite CTC       | Two-pass   |              4.883 |          9.171 |                5.496 |
| Speech Qwen 1.7B  | Parakeet TDT v3   | Two-pass   |              4.851 |          9.497 |                5.515 |
| Speech Qwen 1.7B  | Fluid Speech Pro  | Two-pass   |              4.804 |          9.217 |                5.434 |
| Fluid Speech Pro  | Speech Qwen 1.7B  | Two-pass   |              4.723 |         10.872 |                5.601 |
| Speech Qwen 1.7B  | Cohere Transcribe | One-pass   |              4.698 |          9.086 |                5.325 |
| Speech Qwen 1.7B  | Cohere Transcribe | Two-pass   |              4.665 |          9.015 |                5.286 |

Sources include the [controlled results](results/public-study/results.tsv), [possessive evaluation][possessive], [bidirectional study][bidirectional], and [Qwen–Cohere comparison][qwen-cohere].

## 1. Consolidate the controlled comparison

**What we tried.** Selected configurations on LibriSpeech dev-other and Loquacious dev.short, then collected the existing public held-out runs. Compared native or matched beam controls, one-pass fusion, and two-pass rescoring for Granite CTC and Parakeet RNN-T with text and speech Qwen. Used paired source-cluster intervals against the better standalone constituent. Subsequently consolidated the Qwen–Cohere comparison under the same evaluation principles.

**Key results.** The original consolidation covered 234 results across 18 model and method families and 13 datasets or subsets. Speech-Qwen was generally more helpful than text-Qwen at the selected operating points. Parakeet-first improved on the better constituent on LibriSpeech test-other and Loquacious, with a large regression on Earnings22.

| Scope                                | Primary        | Primary alone | Speech-Qwen alone | One-pass fusion |
| ------------------------------------ | -------------- | ------------: | ----------------: | --------------: |
| Open ASR mean (7 sets)               | Granite        |        6.482% |            5.707% |          5.811% |
| Open ASR mean (7 sets)               | Parakeet RNN-T |        8.229% |            5.707% |          7.059% |
| LibriSpeech test-other               | Parakeet RNN-T |        2.099% |            2.862% |          1.962% |
| Loquacious test                      | Parakeet RNN-T |        4.353% |            4.973% |          4.163% |
| Earnings22                           | Parakeet RNN-T |        8.882% |            5.652% |          7.483% |
| AppTek pooled (49 deduplicated sets) | Granite        |       11.576% |            9.370% |         10.580% |
| AppTek pooled (49 deduplicated sets) | Parakeet RNN-T |       12.888% |            9.370% |         10.827% |

**Conclusion.** Gains over the primary recognizer can coexist with losses against the better constituent. Measure both comparisons and the additional cost. The public and AppTek results show that a useful fusion setting can depend strongly on the domain.

**Evidence.** [Public study summary](PUBLIC_STUDY_SUMMARY.md), [full WER tables](results/public-study/tables.md), [paired intervals and timing](results/public-study/metrics.md), [Qwen–Cohere comparison][qwen-cohere], [AppTek handoff][apptek] and [deduplicated pooled results][apptek-pool].

## 2. Measure error complementarity

**What we tried.** Aligned the standalone and fused hypotheses to shared references. Measured model-specific correct words, errors shared by both models, and errors each fusion corrected or introduced. Calculated reference-picked oracles for standalone outputs and later for candidate pools.

**Key results.** The 16 + 16 union oracle improved on the better single-model oracle by 0.13–0.82 points on all six comparable sets. On AppTek, 80–93% of fusion-introduced errors relative to Speech-Qwen coincide with errors made by the primary recognizer.

| Scope                                                                   | Better baseline WER | Oracle WER |
| ----------------------------------------------------------------------- | ------------------: | ---------: |
| LibriSpeech dev-other, Parakeet and Qwen standalones                    |              2.036% |     1.533% |
| Loquacious dev.short, Parakeet and Qwen standalones                     |              3.951% |     3.236% |
| Open ASR mean (6 sets with oracles), Qwen and Cohere 16-candidate pools |              2.886% |     2.549% |

For the Open ASR row, the baseline is the better single-model oracle per set. Earnings22 uses recording-level scoring and is outside this oracle comparison.

**Conclusion.** The models make meaningfully different errors, and the extra candidates sometimes include a more accurate transcript. The oracle measures the opportunity in the evaluated hypotheses. The AppTek co-occurrence analysis leaves open whether a correct alternative was absent, pruned, or assigned a worse score.

**Evidence.** [Complementarity report][complementarity], [development diagnostics](results/public-study/diagnostics.md), [error attribution](results/public-study/attribution.md), [public union report][union], and [AppTek handoff error analysis][apptek].

## 3. Diagnose missed headroom

**What we tried.** Checked whether more accurate alternatives were present in public n-best lists and how they ranked. On AppTek, replayed the Granite-first fusion score for fixed Speech-Qwen alternatives after mapping them to Granite’s transcription conventions. Compared separate and merged Qwen–Cohere pools using joint scores, and re-selected from the saved public union scores with Cohere candidates filtered out to isolate pool expansion at the same weight.

**Key results.** With the scoring rule and weight fixed, adding Cohere candidates raised average WER at both budgets. A VoxPopuli winner omitted “and I quote.” Its joint cost was 33.84 versus 37.63 for the correct Qwen candidate. The AppTek union gained only 0.01–0.03 points over the original Qwen-8 rescoring on its three held-out sets.

| Open ASR mean (7 sets), matched scoring | Qwen-only pool | Qwen + Cohere pool |  Δ WER |
| --------------------------------------- | -------------: | -----------------: | -----: |
| 8 candidates per generator              |         5.399% |             5.420% | +0.021 |
| 16 candidates per generator             |         5.372% |             5.491% | +0.119 |

| Diagnostic                                                              | Set                                          |      Units or segments |
| ----------------------------------------------------------------------- | -------------------------------------------- | ---------------------: |
| Parakeet pool oracle worse than standalone Qwen                         | LibriSpeech dev-other / Loquacious dev.short |                34 / 44 |
| Parakeet pool could match or beat Qwen, selected result was worse       | LibriSpeech dev-other / Loquacious dev.short |               93 / 142 |
| Convention-mapped Qwen scores better than returned Granite-first output | AppTek dev meetings / finance                | 1 of 431 / 26 of 4,252 |

The AppTek counts cover scorable segments where the original outputs differed. The mean cost gap favored the returned output and was mostly acoustic.

**Conclusion.** Both candidate coverage and score ranking limit the tested systems. The fixed-hypothesis comparison establishes individual search errors and shows that the objective often favors the returned hypothesis among the alternatives tested. Its conclusions apply to that replay and candidate set. The union results justify retaining single-pool rescoring as the main two-pass method, with merged-pool oracles available for diagnosing headroom.

**Evidence.** [Public candidate-ranking report][ranking], [diagnostic tables](results/public-study/diagnostics.md), [union report][union], and the AppTek fixed-hypothesis and cross-scoring updates supplied in the study conversation. The [AppTek handoff][apptek] documents the original diagnostic design. The public matched-pool numbers above come from filtering the completed union job’s per-candidate `combined-scores.jsonl` and rescoring the selections with the benchmark scorer.

## 4. Analyze difficult conditions in the existing data

**What we tried.** Broke errors down by source, duration, word frequency, digits, and transcription conventions. Tested contraction variants in auxiliary rescoring. Separately tested Granite possessive reconstruction as a text rule on native outputs and as a Speech-Qwen-scored variant in the two-pass pipeline.

**Key results.** Granite + Speech-Qwen 1.7B raised accuracy on words absent from the LibriSpeech LM training text from 35.26% to 43.16% on dev-other and from 67.59% to 72.74% on dev.short. The Granite deficit was larger on units where Speech-Qwen emitted contractions. Generic contraction variants changed WER by at most 0.006 points in the development ablation. The targeted possessive rule had a larger effect.

| Evaluation             | Literal Granite two-pass WER | With possessive reconstruction | Standalone Speech-Qwen |
| ---------------------- | ---------------------------: | -----------------------------: | ---------------------: |
| Open ASR mean (7 sets) |                       5.860% |                         5.701% |                 5.707% |
| LibriSpeech test-other |                       2.443% |                         2.114% |                 2.862% |
| Loquacious test        |                       4.603% |                         4.333% |                 4.973% |
| GigaSpeech             |                       7.942% |                         7.724% |                 7.289% |

**Conclusion.** Specific output conventions explain some correctable errors. The possessive result supports targeted reconstruction. Word frequency in one LM corpus is a useful descriptive slice, and evidence about pretraining exposure or independently labeled proper names is still missing. The duration slices characterize the existing inputs. They leave natural long-form behavior open.

**Evidence.** [Public frequency and duration diagnostics](results/public-study/diagnostics.md), [transcription-convention pilot review](PUBLIC_PILOT_REVIEW_20261118.md), [contraction review](CONTRACTION_REVIEW_20261119.md), [possessive evaluation][possessive], and [Loquacious source breakdown][loquacious].

## 5. Run a controlled noise pilot

**What we tried.** Evaluated Parakeet, Speech-Qwen 1.7B, and their selected one-pass fusion on 256 LibriSpeech development utterances in clean, 20 dB, and 10 dB stationary white noise. Held audio content, segmentation, references, and decoding settings fixed. Resampled the same source chapters across conditions to compare how the fusion gain changed with noise.

**Key results.** Parakeet was the better standalone at every noise level. The intervals for the change in fusion gain relative to clean included zero at both noise levels. Fusion RTF stayed around 1.37.

| Pilot condition | Parakeet WER | One-pass fusion WER |  Δ vs Parakeet [95% CI] |
| --------------- | -----------: | ------------------: | ----------------------: |
| Clean           |       2.095% |              1.862% | −0.233 [−0.409, −0.062] |
| 20 dB           |       2.367% |              2.249% | −0.117 [−0.326, +0.093] |
| 10 dB           |       4.306% |              3.879% | −0.428 [−0.725, −0.118] |

**Conclusion.** Fusion retained a gain at 10 dB on this synthetic pilot. The experiment leaves open whether fusion becomes more useful as audio worsens or behaves similarly under realistic noise and across other model pairs.

**Evidence.** [Noise report][noise] and [paired cross-condition analysis](PUBLIC_PILOT_REVIEW_20261118.md#controlled-white-noise).

## 6. Compare search directions

**What we tried.** Tested both directions of fixed-weight label-synchronous one-pass fusion between Qwen-ASR 1.7B and Cohere Transcribe, with each model’s beam-8 standalone control. Compared with both directions of single-pool two-pass rescoring. Also tested Speech-Qwen-first rescoring with other recognizers and compared it with the transferred AM-first conditions on AppTek.

Extended Qwen-first one-pass fusion to Granite CTC, Parakeet RNN-T, Parakeet TDT v3, and Fluid Speech Pro using alignment prefix scores. EOS reconciles the running score with the complete alignment cost used by the two-pass scorer. The development pilot used the same 128 utterances per corpus for all conditions.

**Key results.** The fixed public Qwen-first weight was 0.5 and the Cohere-first weight was 0.1. The better one-pass direction on each set beat the better of the two standalones on nine of ten held-out datasets. VoxPopuli was the exception. The per-set comparison describes direction sensitivity. Among fixed public directions, Qwen-first had the lower Open ASR mean. The two-pass results had a slight mean WER edge and lower recorded RTF in both directions.

| Primary, Open ASR mean (7 sets) | Standalone WER | One-pass WER | Two-pass WER | Pooled one-pass / two-pass RTF |
| ------------------------------- | -------------: | -----------: | -----------: | -----------------------------: |
| Qwen-ASR 1.7B                   |         5.707% |       5.325% |       5.286% |                  0.512 / 0.173 |
| Cohere Transcribe               |         5.969% |       5.535% |       5.518% |                  0.496 / 0.070 |

In the matched pilot, standalone Qwen averaged 3.710% WER. All four alignment scorers passed eight completed-path checks each, with a maximum absolute error of 0.0045. The one-pass weights below were chosen on the pilot.

| Auxiliary | Best tested one-pass weight | One-pass dev mean WER | Frozen two-pass dev mean WER |
|---|---:|---:|---:|
| Granite CTC | 1 | 3.143% | 3.189% |
| Parakeet RNN-T | 1 | 3.112% | 3.112% |
| Parakeet TDT v3 | 0.1 and 0.25 | 3.423% | 3.496% |
| Fluid Speech Pro | 0.5 | 3.516% | 3.446% |

At Parakeet TDT weight 0.5, one Loquacious hypothesis hit the output cap and accounted for 408 of 428 insertions. Three outputs hit the cap at 0.75. Both lower weights reached EOS throughout the pilot.

**Conclusion.** The choice of primary can change which system works best. Cohere-first was stronger on AMI and LibriSpeech test-other, while Qwen-first gave the best fixed Open ASR average. Granite and Parakeet RNN-T reproduced the two-pass gains in the development pilot. The next comparison is on the full development sets, where the tuning sample has less influence on the choice. The measured runtimes describe practical operating points with different scoring and candidate budgets.

**Evidence.** [Qwen-first alignment-fusion pilot][acoustic-prefix], [one-pass dev and parity report][labelsync-dev], [held-out one-pass report][labelsync-test], [public paired comparison][qwen-cohere], [bidirectional two-pass report][bidirectional], and [Speech-Qwen-primary pilot][speech-primary].

## 7. Pilot natural long-form audio

**What we tried.** Audited duration slices and scored some public data at recording level after recognizing supplied chunks. Specified an AppTek pilot that compares fixed common boundaries with the models’ actual long-form pipeline on the same recordings. The follow-up can vary context carry after the segmentation comparison checks out.

**Key results.** The current evidence comes from segmented inputs. A baseline for natural long recordings is pending.

| Evaluation                       | Recognition input                           | Coverage result                                           |
| -------------------------------- | ------------------------------------------- | --------------------------------------------------------- |
| Public Qwen–Cohere held-out runs | Supplied clips                              | 0 clips needed the 40-second split                        |
| Public Earnings22                | Supplied chunks                             | Scored against six recording-level references             |
| AppTek short-form pilot          | Reference segments                          | Telephony, meetings, and finance earnings calls evaluated |
| AppTek natural long-form pilot   | Common segments and full-recording pipeline | Standalone baselines pending                              |

**Conclusion.** The effect of natural long recordings and longer linguistic context remains open. The next checkpoint is standalone Qwen and Cohere on the same long recordings, using one recording-level reference per recording, with coverage, ordering, overlap, and truncation verified. Add the frozen fusion methods once those checks pass.

**Evidence.** [Long-form design in the plan](MODEL_COMBINATION_RESEARCH_PLAN.md#7-pilot-natural-long-form-audio), [held-out segmentation counts][labelsync-test], and [AppTek pilot instructions](APPTEK_NEXT_TASKS.md#establish-the-long-form-baseline-and-segmentation-check).

## 8. Validate with additional recognizers

**What we tried.** Benchmarked Parakeet TDT v3 and Cohere Transcribe, and included Fluid Speech Pro in the bidirectional two-pass comparison. Tested native and RASR TDT decoding and checked ONNX cost parity and short beam-1 transcript parity. Evaluated Cohere in both directions in one pass and two passes.

**Key results.** The TDT dev sanity check had a maximum ONNX cost difference of `3.8e-5` and matched native transcripts on all eight beam-1 probe clips. TDT-first speech fusion lowered WER from 3.233% to 2.887% on dev-other and from 5.041% to 4.768% on dev.short. The stronger standalone controls still led on both dev sets.

| Qwen-first method                            | Open ASR mean WER (7 sets) |
| -------------------------------------------- | -------------------------: |
| Qwen standalone from the two-pass comparison |                     5.705% |
| Rescore with Parakeet TDT v3                 |                     5.515% |
| Rescore with Fluid Speech Pro                |                     5.434% |
| Rescore with Cohere Transcribe               |                     5.286% |

**Conclusion.** The effect generalizes across several pretrained model pairs, with different margins and preferred directions. Cohere is a strong partner in the tested recipes. An overall model ranking is insufficient for selecting a fusion partner on a particular domain. TDT v2 remains an untested checkpoint in this comparison.

**Evidence.** [TDT development report][tdt], [TDT design notes](PARAKEET_TDT.md), [bidirectional Open ASR tables][bidirectional], and [Qwen–Cohere paired comparison][qwen-cohere].

## 9. Consider three-model fusion

**What we tried.** Completed pairwise rescoring, error-complementarity analyses, and the Qwen–Cohere union diagnostic. Three-model fusion remains deferred under the plan’s decision gate.

**Key results.** The union analysis motivates two checks for the three-model decision. Both are still open.

| Decision criterion                                            | Evidence so far                                              |
| ------------------------------------------------------------- | ------------------------------------------------------------ |
| A third model corrects errors that remain after the best pair | Residual-error overlap with a third model remains unmeasured |
| A third model improves WER at an acceptable additional cost   | Three-model WER and RTF remain unmeasured                    |

**Conclusion.** The current evidence supports using the two-model methods as the main study. A three-model experiment would require an explicit residual-error comparison with the best pair and a simpler rescoring control.

**Evidence.** [Three-model decision gate](MODEL_COMBINATION_RESEARCH_PLAN.md#9-consider-three-model-fusion-only-with-evidence-of-added-information), [complementarity report][complementarity], and [public union results][union].

## 10. Confirm the results and decide the paper scope

**What we tried.** Transferred frozen public AM-first settings to AppTek. On separate AppTek pilots, selected rescoring weights on meetings and finance dev data, then tested them on reference-segmented telephony, meetings, and finance earnings calls. Compared the original beam-dependent Cohere rescoring rule and a lowercase rule found after inspecting those held-out results, with paired recording-level intervals. Timed the lowercase scoring job directly and checked its costs against the frozen scores.

**Key results.** The paired intervals favor the original Cohere rule on meetings and finance. All three intervals favor lowercase Cohere in the post-hoc comparison. The lowercase timing run reproduced 85,484 candidate scores exactly, and its scoring RTF excludes model loading. The Qwen first pass took 0.12–0.14 RTF. The intervals for the union versus lowercase rescoring crossed zero on all three sets.

| AppTek set             | Original Cohere vs Granite, Δ WER [95% CI] | Lowercase Cohere vs Granite, Δ WER [95% CI] | Granite / lowercase Cohere scoring RTF |
| ---------------------- | -----------------------------------------: | ------------------------------------------: | -------------------------------------: |
| Telephony              |                       −0.03 [−0.08, +0.03] |                        −0.07 [−0.13, −0.01] |                          0.006 / 0.016 |
| Meetings               |                       −0.16 [−0.24, −0.08] |                        −0.17 [−0.25, −0.09] |                          0.007 / 0.017 |
| Finance earnings calls |                       −0.10 [−0.16, −0.01] |                        −0.10 [−0.16, −0.01] |                          0.005 / 0.008 |

**Conclusion.** The current evidence supports a paper about when pretrained recognizers can be combined profitably, with search direction, ranking, transcription conventions, and computational cost as explanatory factors. Use the original beam-dependent Cohere result as the frozen AppTek comparison. Present the lowercase result as an exploratory and cheaper variant. One untouched evaluation with Qwen beam 8, lowercase Cohere scoring at weight 1, and matched standalone Qwen and Granite controls is pending. The long-form pilot defines a separate question and remains open.

**Evidence.** [AppTek transfer handoff][apptek], [public study summary](PUBLIC_STUDY_SUMMARY.md), [public paired comparison][qwen-cohere], and the final AppTek paired-comparison and timing update supplied in the study conversation. The [next AppTek task brief](APPTEK_NEXT_TASKS.md) records the confirmation protocol.

[apptek]: ../../../../../../../../handoff/README.md
[acoustic-prefix]: ../../../../../../../../output/reports/asr-lm/qwen-acoustic-prefix.md
[apptek-pool]: ../../../../../../../../handoff/out/pooled_suite.tsv
[bidirectional]: ../../../../../../../../output/reports/asr-lm/bidirectional-open-asr.md
[complementarity]: ../../../../../../../../output/reports/asr-lm/error-complementarity-selected.md
[labelsync-dev]: ../../../../../../../../output/reports/asr-lm/labelsync-fusion.md
[labelsync-test]: ../../../../../../../../output/reports/asr-lm/labelsync-fusion-evaluation.md
[loquacious]: ../../../../../../../../output/reports/asr-lm/loquacious.md
[noise]: ../../../../../../../../output/reports/asr-lm/noise-pilot.md
[possessive]: ../../../../../../../../output/reports/asr-lm/possessive-evaluation.md
[qwen-cohere]: ../../../../../../../../output/reports/asr-lm/qwen-cohere-comparison.md
[ranking]: ../../../../../../../../output/reports/asr-lm/candidate-ranking-librispeech-dev-other.md
[speech-primary]: ../../../../../../../../output/reports/asr-lm/speech-primary.md
[tdt]: ../../../../../../../../output/reports/asr-lm/parakeet-tdt.md
[union]: ../../../../../../../../output/reports/asr-lm/union-rescoring.md
[seven-set]: ../../../../../../../../output/reports/asr-lm/open-asr-seven-set.md
