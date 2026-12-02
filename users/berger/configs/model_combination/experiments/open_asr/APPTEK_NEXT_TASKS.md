# AppTek agent prompt

> Superseded by the [2026-12-02 brief](APPTEK_NEXT_TASKS_20261202.md). Kept for the record of what was requested in November.

Please start two tasks on the AppTek setup. The short-form run confirms a frozen system on fresh data. The long-form pilot validates the evaluation pipeline before we run fusion on it.

## Confirm the lowercase rescoring result

The prior AppTek evaluation found that Speech-Qwen 1.7B beam-8 followed by Cohere scoring of the lowercase Qwen candidates improves on Granite rescoring on all three evaluated sets. The lowercase rule was chosen after viewing those results. The timed Cohere-only rescoring job reproduced all 85,484 frozen candidate costs, and the second Cohere candidate pool brought at most a small incremental gain.

1. Choose one untouched AppTek short-form evaluation set with a meaningful number of independent recordings. Record the dataset version, eligibility and exclusion rules, reference normalization, and recording grouping before looking at results. Prefer a domain representative of the intended use. If only previously examined material is available, report that as a blocker for confirmation.
2. Freeze the exact timed lowercase recipe. Use the same Speech-Qwen 1.7B beam-8 pool and first-pass costs from the prior recipe. Score the lowercase form with the same audio-conditioned Cohere scorer at weight **1.0** and keep the selected candidate's original text for WER. Reuse the same Qwen pool for standalone top-1 and Granite CTC rescoring at weight **0.1**. Generate the pool once.
3. Prespecify the primary comparison as lowercase Cohere rescoring versus Granite rescoring and the secondary comparison versus standalone Qwen. Report WER, I/D/S, paired WER differences with recording-level 95% bootstrap intervals on shared resamples, changed selections and fallbacks. Keep timings on the same GPU queue. Measure first-pass RTF and incremental rescoring RTF separately, with model loading reported separately. Include audio hours, recording and segment counts, software revisions, and recorded job parameters.

## Establish the long-form baseline and segmentation check

1. Identify a small representative set of natural long recordings with complete references and, ideally, reliable timestamps. Record the selection and duration distribution. Start with meetings or earnings calls if suitable material is available. Use a small smoke sample from the pilot to check the data and scoring hooks before running the whole pilot.
2. Run the standalone Speech-Qwen 1.7B and Cohere Transcribe systems in two conditions on the same recordings. In the **common-segment** condition both models receive exactly the same predefined boundaries. In the **long-form** condition pass the full recording to each documented long-form pipeline, and record its actual chunk boundaries, overlap, maximum model input duration and context behavior. Use reset linguistic history where configurable in the first comparison. If a pipeline carries context by design, document that and keep it visible when interpreting the comparison. We can test context carry separately once these baselines are sound.
3. Score both outputs against the same full-recording reference. Check complete recording and chunk coverage, ordering, and overlap handling, including empty or truncated chunks. Record WER and I/D/S by recording and duration band, repetitions, output-cap hits, RTF, and peak GPU memory. Keep partial output at the existing output limit and count it. Distinguish the duration passed to the pipeline from the duration actually seen in an individual model call.
4. Send back a compact baseline table, the scoring and segmentation checks, and any software or data blockers. This is the breakpoint before transferring frozen fusion to the pilot. Please keep all AppTek audio and hypotheses on the company side and share aggregate results and config details cleared for handoff.
