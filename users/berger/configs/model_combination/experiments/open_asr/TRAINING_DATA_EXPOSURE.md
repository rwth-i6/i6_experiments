# Training-data exposure of the pretrained ASR models

Compiled 2026-12-02 from public model cards, technical reports and blogs. All sources were accessed on that date.

**Purpose:** record, for each pretrained model used in the fusion experiments, whether its *documented* training data contains each
evaluation corpus, or audio from the same source or domain. This helps explain when fusion helps: a model can be in-domain on a test set
because it was trained on that corpus's train split.

**Legend**

| Mark | Meaning |
|---|---|
| **Yes** | The corpus is explicitly listed as training data on the model card or in the official report. Normally this means the train split. No card names the split it used. |
| **Inferred** | Not listed by name. Overlap follows from the composition of a listed aggregate set (Granary, MOSEL, NeMo ASR Set) or from a shared upstream source, e.g. LibriVox audio or VCTK. The reason is given in the cell or the notes. |
| **No** | Not listed, and the model card gives what appears to be a complete data list. |
| **No\*** | Not in the public list, but the model also used an undisclosed private subset (parakeet-rnnt-1.1b: 40k h private), so this cannot be ruled out. |
| **Undisclosed** | The card and report give no dataset-level information that settles the question. |

## Matrix

Rows are evaluation corpora and columns are models. The table is transposed for readability.

| Eval corpus | Qwen3-ASR-1.7B / 0.6B | Cohere Transcribe | Granite CTC (5.0-470m-turboctc-nc) | parakeet-rnnt-1.1b | parakeet-tdt-0.6b-v3 | Fluid Speech Pro |
|---|---|---|---|---|---|---|
| AMI (IHM) | Undisclosed | Undisclosed | **Yes** (150 h; also part of the 2,000 h synthetic concatenation) | No\* | **Yes** (in NeMo ASR Set 3.0) | Inferred (via base v3) |
| Earnings22 | Undisclosed | Undisclosed | **Yes** (100 h from `esb/datasets`, plus 500 h synthetic multi-speaker built from Earnings-22) | No\* | No | Undisclosed |
| GigaSpeech | Undisclosed | Undisclosed | **Yes** (10,000 h) | No\* | No (YouTube/podcast domain overlaps YODAS/YTC) | Undisclosed |
| SPGISpeech | Undisclosed | Undisclosed | **Yes** (4,900 h) | No\* | No | Undisclosed |
| VoxPopuli (en) | Undisclosed | Undisclosed | **Yes** (500 h) | **Yes** (VoxPopuli EN; Europarl-ASR EN is also listed) | Inferred (Granary includes MOSEL, which pseudo-labels VoxPopuli; Europarl-ASR is listed) | Inferred (via base v3) |
| URGENT 2024 | Undisclosed | Undisclosed | Inferred (same source: CommonVoice; LibriVox via MLS/LibriSpeech) | Inferred (same source: VCTK, WSJ, CommonVoice v7, LibriVox via LibriSpeech/MLS) | Inferred (same source: VCTK, CommonVoice v7, LibriVox via LibriSpeech/MLS/LibriLight) | Inferred (via base v3) |
| Monsoon en-IN | Undisclosed | Undisclosed | No | No\* (National Speech Corpus is Singapore English, a different accent) | No | Undisclosed |
| LibriSpeech | Undisclosed | Undisclosed (MLS, a LibriVox source, is named) | **Yes** (960 h) | **Yes** (960 h) | **Yes** (960 h) | Inferred (via base v3) |
| Loquacious Set | Undisclosed | Undisclosed | Inferred (4 of 5 sources: CV, LibriSpeech, VoxPopuli, YODAS) | Inferred (4 of 5 sources: CV, LibriSpeech, VoxPopuli, People's Speech) | Inferred (4 of 5 sources: CV, LibriSpeech, VoxPopuli via MOSEL, YODAS via Granary) | Inferred (via base v3) |
| TED-LIUM | Undisclosed | Undisclosed | No | No\* | No | Undisclosed |
| Common Voice | Undisclosed | Undisclosed | **Yes** (CV 17, 2,500 h) | **Yes** (CV 7.0) | **Yes** (CV 7.0) | Inferred (via base v3) |
| People's Speech | Undisclosed | Undisclosed | No | **Yes** (12,000 h subset) | No | Undisclosed |
| YODAS | Undisclosed | Undisclosed | **Yes** (8,900 h) | No\* | **Yes** (listed as a Granary component) | Inferred (via base v3) |
| NeMo ASR Set / Granary | Undisclosed | Undisclosed | No (shares the YODAS and VoxPopuli sources) | Not named. The public list overlaps NeMo ASR Set 3.0 heavily. | **Yes** (Granary ~660k h pseudo-labeled + NeMo ASR Set 3.0, 10k h) | Inferred (via base v3) |
| Earnings21 | Undisclosed | Undisclosed | No | No\* | No | Undisclosed |
| **Test-split exclusion claimed?** | No statement | **Yes**: "audio decontamination checks for test/train overlap" | No statement | No statement | No statement | No statement |
| **License** | Apache-2.0 | Apache-2.0 | CC-BY-NC-SA-4.0 (non-commercial) | CC-BY-4.0 | CC-BY-4.0 | CC-BY-4.0 |

## Per-model notes

### 1. Qwen3-ASR-1.7B (and 0.6B)
- **Model cards:** https://huggingface.co/Qwen/Qwen3-ASR-1.7B and https://huggingface.co/Qwen/Qwen3-ASR-0.6B. Both say only that the models "leverage large-scale speech training data and the strong audio understanding ability of their foundation model Qwen3-Omni". Neither card names any datasets, and the 0.6B card adds nothing different.
- **Technical report:** https://arxiv.org/abs/2601.21337 (HTML: https://arxiv.org/html/2601.21337v2). Training happens in four stages:
  - AuT pretraining on "approximately 40 million hours of pseudo-labeled ASR data, where the majority is in Chinese and English".
  - Omni pretraining on 3T tokens.
  - ASR SFT on "a substantially smaller set of multilingual data that is disjoint from the pretraining corpus".
  - RL on about 50k utterances.
- No corpus is named for any stage, and the report says nothing about test-set exclusion. The English benchmarks it reports include LibriSpeech, GigaSpeech, CommonVoice-en, FLEURS-en, MLS-en, TED-LIUM and VoxPopuli.
- **Conclusion:** everything is Undisclosed. At 40M hours of pseudo-labeled web-scale data, exposure to the sources of most public corpora is plausible but undocumented.

### 2. Cohere Transcribe (cohere-transcribe-03-2026)
- **Model card:** https://huggingface.co/CohereLabs/cohere-transcribe-03-2026. The card is gated, so its raw README could not be fetched; the rendered page was read instead. It says the model was "trained from scratch" on 14 languages, gives no dataset list, and uses the Apache-2.0 license.
- **Release blog:** https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release. It describes:
  - "0.5M hours of curated audio transcript pairs", augmented "with synthetic data".
  - A filtering step: "We filtered subsets of the data mix with an internal cleaning pipeline".
  - Open datasets without punctuated references: "train on open datasets for which there is no cased or punctuated reference transcriptions (e.g. multilingual librispeech)".
  - A decontamination claim: "we also ran audio decontamination checks for test/train overlap". The blog does not say which test sets were checked.
- **Announcement:** https://cohere.com/blog/transcribe has no data details.
- **Conclusion:** everything is Undisclosed. MLS is the only open dataset named, and it is LibriVox-derived, which is the same source as LibriSpeech and part of URGENT. Cohere is the only one of the six that explicitly claims a test/train decontamination check.

### 3. Granite CTC (ibm-granite/granite-speech-5.0-470m-turboctc-nc)
- **Model card:** https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc-nc. It reports about 75k hours of English public data:
  - CommonVoice-17: 2,500 h
  - MLS: 44,600 h
  - LibriSpeech: 960 h
  - VoxPopuli: 500 h
  - YODAS: 8,900 h
  - AMI: 150 h
  - Earnings-22: 100 h (`esb/datasets`)
  - GigaSpeech: 10,000 h
  - SPGISpeech: 4,900 h
- It also lists 2,740 h of synthetic data:
  - 2,000 h of multi-speaker concatenations from MLS, YODAS, CV17, VoxPopuli and AMI.
  - 500 h of multi-speaker segments from Earnings-22.
  - 240 h of TTS (StyleTTS2) utterances with numbers, URLs and similar content, written by gpt-oss.
- The card links no paper and does not say which splits were used. Presumably these are the train splits; ESB provides train, validation and test splits for Earnings-22, AMI, GigaSpeech, SPGISpeech and VoxPopuli.
- License: CC-BY-NC-SA-4.0, "intended for research and non-commercial use-only".
- **Conclusion:** this is the most in-domain model for the Open ASR Leaderboard. It trained on the train data of 6 of the 7 original leaderboard corpora; TED-LIUM is the only one missing.

### 4. nvidia/parakeet-rnnt-1.1b
- **Model card:** https://huggingface.co/nvidia/parakeet-rnnt-1.1b. It reports "64K hours of English speech collected and prepared by NVIDIA NeMo and Suno teams":
  - **40K h private subset (undisclosed)**
  - 24K h public:
    - LibriSpeech (960 h)
    - Fisher
    - Switchboard-1
    - WSJ-0/1
    - National Speech Corpus Parts 1 and 6
    - VCTK
    - VoxPopuli (EN)
    - Europarl-ASR (EN)
    - MLS-EN (2,000 h subset)
    - Common Voice v7.0
    - People's Speech (12,000 h subset)
- Paper: https://arxiv.org/abs/2305.05084 (FastConformer). License: CC-BY-4.0.
- The card has no statement about test-set exclusion. It does evaluate on AMI, Earnings-22, GigaSpeech, LibriSpeech, SPGISpeech, TED-LIUM v3, VoxPopuli and MCV 9.0.
- **Conclusion:** AMI, Earnings-22, GigaSpeech, SPGISpeech, TED-LIUM and YODAS are absent from the public list, but the 40K h private subset means they cannot be ruled out (No\*).

### 5. nvidia/parakeet-tdt-0.6b-v3
- **Model card:** https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3. The training data is "the combination of Granary dataset's ASR subset and in-house dataset NeMo ASR Set 3.0":
  - **NeMo ASR Set 3.0** (10k h, human-transcribed): LibriSpeech (960 h), Fisher, National Speech Corpus Part 1, VCTK, Europarl-ASR, MLS, Mozilla Common Voice v7.0 and **AMI**.
  - **Granary** (660k h, pseudo-labeled): YTC, MOSEL and YODAS.
- The model was initialized from a CTC checkpoint pretrained on Granary. A stage-2 fine-tune used about 7,500 h of NeMo ASR Set 3.0.
- License: CC-BY-4.0. The card has no test-exclusion statement.
- **Granary composition:**
  - Paper: https://arxiv.org/abs/2505.13404 (HTML v2: https://arxiv.org/html/2505.13404v2). It describes MOSEL as "VoxPopuli and LibriLight, pseudo-labeled using Whisper-large-v3", and YTC/YODAS as YouTube-caption sources.
  - Dataset card: https://huggingface.co/datasets/nvidia/Granary lists the sources YODAS, YTC, VoxPopuli and LibriLight.
  - MOSEL paper: https://arxiv.org/abs/2410.01036.
- **Conclusion:** the model has direct exposure to AMI, LibriSpeech, Common Voice and YODAS.
  - VoxPopuli audio is included via MOSEL, as pseudo-labels rather than human transcripts.
  - LibriVox audio is included via LibriLight, MLS and LibriSpeech.
  - YouTube audio in YODAS/YTC is in the same domain as GigaSpeech's YouTube portion, but GigaSpeech itself is not listed.
- Note that the NeMo ASR Set list on this card differs from the parakeet-rnnt-1.1b public list: AMI is now included, and VoxPopuli, People's Speech, Switchboard and WSJ are not listed.

### 6. Fluid Speech Pro (FluidVoice-Labs/fluid-speech-pro)
- **Model card:** https://huggingface.co/FluidVoice-Labs/fluid-speech-pro. It is "Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra, both CC BY 4.0", plus one small extra block after subsampling (0.63B parameters).
- The card says nothing about FluidVoice's own fine-tuning data. It cites only the FastConformer and TDT papers (https://arxiv.org/abs/2305.05084, https://arxiv.org/abs/2304.06795).
- It evaluates on AMI, Earnings-22, GigaSpeech, SPGISpeech, URGENT 2024, Voice Arena Monsoon and VoxPopuli, and states that it uses the "clean mode, which matches SPGISpeech's edited references" for SPGISpeech.
- License: CC-BY-4.0.
- **Parakeet Ultra:** card at https://huggingface.co/moondream/parakeet-ultra, blog at https://moondream.ai/blog/introducing-parakeet-redux-and-ultra. Ultra is a post-trained parakeet-tdt-0.6b-v3, and neither page discloses the post-training data. Ultra's card does mention MUSAN noise ("the half of the corpus not used for training"), which means MUSAN was used in post-training. A third-party summary also notes that "Moondream does not disclose its post-training data": https://github.com/getdictus/dictus-android/issues/122.
- **Conclusion:** the model inherits everything in parakeet-tdt-0.6b-v3, which is marked Inferred (via base v3). Two further post-training stages, Moondream's and FluidVoice's, are undisclosed. Corpora that are No for v3 are therefore Undisclosed here, not No.

## Aggregate and eval-set composition (for the Inferred cells)
- **Loquacious Set:** source https://huggingface.co/datasets/speechbrain/LoquaciousSet.
  - Training sources: VoxPopuli, LibriHeavy, YODAS, People's Speech and CommonVoice 18.0. LibriSpeech contributes dev-other/test-other only.
  - "For dev and tests splits, only data from the corresponding dev and test sets of the considered dataset is used (i.e. not extracted from the train except for YODAS)."
  - YODAS has no official test split, so the Loquacious YODAS dev/test utterances are carved out of YODAS itself. Models trained on YODAS (Granite and parakeet-tdt-v3 via Granary) may have seen those exact utterances, so this is a real test-overlap risk, not only a domain overlap.
- **URGENT 2024:** source https://urgent-challenge.github.io/urgent2024/data/.
  - Speech sources: LibriVox (via DNS5), LibriTTS, CommonVoice 11.0 (en), VCTK and WSJ.
  - The blind test set mixes simulated audio from the same sources with real recordings from undisclosed sources.
  - The marks therefore reflect overlap with speech *sources*. They do not mean the noisy test utterances were seen.
- **Monsoon en-IN:**
  - Dataset: https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN. It is a newly collected, speaker-disjoint conversational Indian-English set, about 5.6 h public.
  - Paper: https://arxiv.org/pdf/2610.26776.
  - None of the listed training sets contains it.

## Caveats
1. "Yes" relies on the card's dataset list. No card states which split it used. The default assumption is the train split, but Granite's Earnings-22 entry points to the `esb/datasets` bundle, which also contains validation and test splits. Only Cohere claims a test/train decontamination check.
2. "No" only means "not documented". Undisclosed data includes Qwen's 40M h, Cohere's 0.5M h, Parakeet-RNNT's 40K h private subset and the Ultra/FluidVoice post-training. Large web-crawled pseudo-labeled sets such as Granary/YTC/YODAS and Qwen's data could also contain re-uploads of public talks, earnings calls or podcasts (TED, Earnings, GigaSpeech sources) without naming those corpora.
3. "Inferred" via a shared source (LibriVox, VCTK, CommonVoice, VoxPopuli audio) is weaker than "Yes":
   - Speakers and utterances may differ.
   - Pseudo-labeled audio (MOSEL VoxPopuli, YODAS) is not the same as training on the human references.
   - CommonVoice versions differ (v7 vs v17 vs v18), and newer versions add data on top of older ones.
4. The parakeet-rnnt-1.1b card does not name "NeMo ASR Set". The overlap with NeMo ASR Set 3.0, as listed on the v3 card, is an observation, not a documented identity.
5. The Cohere model card is gated. Its raw README was not readable without authentication, so this table relies on the rendered card page and the HF release blog.
6. The Fluid Speech Pro and Parakeet Ultra cards may be updated. Re-check them before camera-ready.
