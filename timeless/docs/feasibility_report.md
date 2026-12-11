# TIMELESS Phase 0: feasibility and literature audit

Date: 2026-12-10. Scope: audit only. No EEG downloaded (only two small public metadata files plus one 1.4 MB trial-level behaviour CSV), no UBM inference, no changes to `ubm-interpretability/`. Everything below was checked against the sources named; items I could not verify are labelled **unverified**. All forward-looking numbers are estimates, not measurements.

## 1. Bottom line

- **A suitable public dataset exists.** [Baykan et al., blocked vs interleaved temporal reproduction](https://gin.g-node.org/doi/EEG_temporal_reproduction) (DOI 10.12751/g-node.89s154, CC0): 27 participants, 64-channel BIDS EEG at 1000 Hz, one auditory interval reproduction per trial, 17,770 behaviour trials, and the reproduced duration for each trial. It is the only candidate I verified that has trial-level *continuous* duration reports.
- **The same physical duration produces different judgments.** Median within-cell SD of reproduction error is 149 ms (cells = subject x range-context x duration, median 56 trials each), against a mean absolute error of 200 ms. Identical stimuli, so stimulus identity cannot explain within-cell EEG differences.
- **Ceiling for the behaviour baseline (leave-one-subject-out ridge):** physical duration alone explains R² = 0.24 of reproduction error; adding condition, block order, previous-trial duration and previous reproduction raises it to 0.27. After cell means, 73% of error variance remains, of which about 8% is stable between-subject offset and the rest is trial-level.
- **Novelty is not assumed.** Single-trial EEG predictors of produced duration (beta power, CNV) and decoding of timing context and decisions are published. I found no work applying a pretrained EEG foundation model to subjective-duration error (two standard searches; absence is not proof). Realistic outcome: UBM may add little over beta/CNV features. The experiment is designed so a null result is informative.
- **Recommendation:** go to Phase 1 with staged downloads (3 then 12 subjects), after approval. Phase 1 is not started.

## 2. Dataset audit

Verified means I read the repository page, API or file directly. Machine-readable version: [`data/datasets.csv`](../data/datasets.csv).

| | Dataset | Subjects | Reports | License | Size | Verdict |
|---|---|---|---|---|---|---|
| A | [G-Node EEG_temporal_reproduction](https://gin.g-node.org/doi/EEG_temporal_reproduction) | 27 (participants.tsv) | Reproduced duration per trial | CC0 1.0 (LICENSE read) | sub-001 `.eeg` 919 MB; ~25 GB total extrapolated | **Selected** |
| B | [G-Node EEG_bisection](https://gin.g-node.org/doi/EEG_bisection) | 19 (Exp 1), 17 (Exp 2) in behaviour CSVs | Short/long only | CC0 (page) | sub-001 Exp 1 `.eeg` 642 MB | Backup: psychometric bias only |
| C | [OSF "Time for What?"](https://osf.io/cr6yg/) (Bueno, Nobre, Cravo, [eNeuro 2024](https://doi.org/10.1523/ENEURO.0351-23.2023)) | not verified | Discrimination and reproduction | none stated on the node | not verified | **Unverified**: README says data sit in a Google Drive folder I did not open |
| D | [Zenodo 22660211](https://zenodo.org/records/22660211) (Silvestrin et al. 2026) | 30 (preprint abstract) | Binary category | CC BY 4.0 | 48.5 GB | Not suitable |
| E | [Zenodo 23366791](https://zenodo.org/records/23366791) explicit vs implicit timing | not verified | Binary (data dictionary) | CC BY 4.0 | 19.0 GB | Not suitable |
| F | [PMC12290544](https://pmc.ncbi.nlm.nih.gov/articles/PMC12290544/) interval reproduction (18 analysed); data at [OSF 3vtg9](https://osf.io/3vtg9/?view_only=300d5c1e3d7e4891a9ba19e209fe5ccd) | 18 | Reproduction | not verified | not verified | **Unverified**: statement says preprocessed EEG only; OSF contents not inspected |

Also seen but not relevant: a retrospective-duration resting-EEG study (128 participants, one estimate per person, no trial-level judgments), and a clinical benchmark that contains a time-interval instruction task. I did not search OpenNeuro's own index directly; the search tool found no OpenNeuro timing dataset, so absence there is **unverified**.

### Why A

- Trial-level continuous report: `RP` (reproduced ms) and `rep_err = RP - targetDur`; I checked the identity holds on all 17,770 rows.
- Six durations (400, 566, 800, 1200, 1697, 2400 ms) in blocked and interleaved range contexts; both blocked-order groups present (14 / 13 participants).
- BIDS layout, standard channel names, event triggers for encoding start/end, reproduction start/end and fixation.
- Smallest dataset with continuous reports; B has more compact files but binary choices cannot define `reported - physical`.

### Facts that constrain the design (verified)

| Item | Value |
|---|---|
| Trials | 17,770 behaviour rows; 605-672 per participant (EEG events imply ~720 per participant; the extra rows appear removed in the behaviour file, to be reconciled against triggers) |
| Cells | median 56 trials per participant x context x duration |
| Error by duration | mean error +189/+224 ms at 400 ms (BR/IR), -93/-171 ms at 2400 ms: strong central-tendency bias |
| Within-cell SD (median) | 149 ms |
| Behaviour-only LOSO R² | duration only 0.239; + condition and block order 0.238; + previous duration 0.257; + previous reproduction 0.272; + trial index 0.272 |
| After removing subject means from target and prediction | 0.259 / 0.258 / 0.279 / 0.278 / 0.279 |
| Residual after cell means | SD 195 ms; between-subject share 8.3%; lag-1 autocorrelation of subject-centred residual 0.078 |
| Serial dependence | corr(error, previous duration minus current duration) = 0.42 across trials (before any model) |
| In-sample R² of cell means | duration 0.25, + condition 0.28, + subject 0.48 (in-sample; subject-specific slopes are large) |
| EEG | 64 channels, 1000 Hz, Brain Products; `EEGReference`, ground and filters recorded as "n/a"; channel 32 is `VEOG` typed as EEG; no pupil or eye tracker documented |
| Paper | Baykan, Zhu, Zinchenko, Shi, [Psychophysiology 2024](https://doi.org/10.1111/psyp.14585) |

Reproduce with `python analysis/behavior_ceiling.py` (output `results/phase0_behavior_baseline.json`).

## 3. Prior work (not exhaustive; two to four searches per topic)

- **EEG signatures of reproduced or estimated duration:** Kononowicz and van Rijn, [Single trial beta oscillations index time estimation](https://doi.org/10.1016/j.neuropsychologia.2015.06.014) (Neuropsychologia 2015): beta power predicts produced duration on single trials; CNV amplitude has a contested single-trial relationship. I read search abstracts only.
- **Temporal context and history:** Damsma, Schlichting, van Rijn, [J Neurosci 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8152605): previous durations modulate CNV, P2 and beta, and interval history is decodable when the current duration is identical. Data availability not confirmed.
- **Decoding timing tasks and decisions:** Bueno, Nobre, Cravo (eNeuro 2024); Arnold, Hohaia, Yarrow, [Neural correlates of subjective timing precision and confidence](https://doi.org/10.1038/s41598-020-59322-7) (Sci Rep 2020, an earlier search summary mischaracterised it as trial-wise decision decoding; I only confirmed title and authors); Silvestrin et al. 2026 preprint (duration and category codes are separable; MVPA).
- **Same dataset:** Baykan et al. (Psychophysiology 2024) report range context changing CNV build-up and offset P2; their own analysis is ERP-based, not predictive of single-trial error.
- **Reproduction signatures:** [Imaging Neuroscience (PMC12290544)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12290544/): motor mu/beta start level and build-up rate, with CNV, in interval reproduction.
- **Foundation models:** CBraMod ([arXiv 2412.07236](https://arxiv.org/abs/2412.07236)), LaBraM and benchmarks ([EEG-FM-Bench 2508.17742](https://arxiv.org/abs/2508.17742), [EEG-Bench 2512.08959](https://arxiv.org/abs/2512.08959), NeuroAtlas) evaluate clinical, BCI and emotion tasks. None of the benchmark summaries I read had a timing-perception category (EEG-Bench contains one clinical interval-instruction dataset). NeuroAtlas reports EEG foundation models not consistently beating general time-series models, a reason to include conventional baselines.
- **UBM-specific:** no prior application found. Overlap of UBM pretraining data with this dataset is **unverified**, as in the motor pilot.

## 4. UBM compatibility

| Requirement | Status |
|---|---|
| Sampling rate | UBM EEG extractor resamples to 200 Hz (config); data are 1000 Hz, so a 5x resample is needed |
| Filtering | 0.1-75 Hz band-pass, 50/60 Hz notches (config); keeps CNV (slow) content only above 0.1 Hz, so very slow drifts are attenuated |
| Tokens | Spatial patches: one token per channel (`num_patches: all`); time patch = 100 samples = **0.5 s** (config `time.patch_size 100`). A 5 s window with 64 channels gives about 640 tokens. Within-trial timing resolution is therefore 0.5 s per token, coarse relative to 400-800 ms stimuli |
| Channels | 63 standard 10-20/10-10 names present in MNE `standard_1005`; `VEOG` is not and must be dropped or typed as EOG (also useful as an ocular covariate) |
| Scaling | The official processor fits a robust scaler per recording; the motor project found that this is not training-only. Reuse the unscaled-cache plus fold-wise scaler approach |
| Windows | UBM docs use 4-8 s windows; trial windows here are 2.6-4.6 s and variable, so batch by duration group |
| Licences | Weights CC BY-NC 4.0 (research use); data CC0 |
| Local runtime | Existing installation on M5 with 16 GiB runs 64-channel 4 s windows (earlier benchmark 0.69 s for a batch of 8 on MPS) |

## 5. Proposed experiment (summary; details in [`experiment_protocol.md`](experiment_protocol.md))

**Target.** `subjective_error = reported_duration - physical_duration` = `RP - targetDur` (ms), per trial. Primary analysis target: error centred within context x duration cell using training-subject cell means, so physical duration and condition are removed by construction; raw error reported secondarily.

**Windows (no response leakage).** Per trial, EEG from 0.7 s before tone onset (warning cue) to the start of the reproduction tone, i.e. 2.6 to 4.6 s depending on duration. The reproduction phase (tone, spacebar press) is excluded from all primary models. A reproduction-phase analysis is a labelled positive control for response contamination, not a perception result. Secondary windows: encoding only; delay only; pre-trial fixation (negative control for state/history).

**Feature sets**
1. Behaviour baseline: duration (one-hot), context, block order, previous duration, previous reproduction, trial index. No EEG.
2. Conventional EEG: pre-stimulus alpha and beta power (arousal/attention proxies), CNV slope and amplitude, offset P2, post-onset beta (Kononowicz and van Rijn), by region, plus VEOG blink rate.
3. UBM: frozen Base embeddings from layers (planned subset 4, 8, 12 after a 3-subject check), keeping the token grid [channel, 0.5 s bin, 768]. Readouts, in order: (i) temporal-bin features with channel pooling to 8 regions; (ii) a small temporal-attention probe on frozen tokens; (iii) global mean pooling as a control. Random-init UBM (three seeds) as a pretraining control.
4. Combined: baseline + conventional, baseline + UBM.

**Evaluation.** Leave-one-subject-out (or grouped folds by subject), all scalers, PCA, hyperparameters (inner subject-grouped CV) fit on training subjects only. Primary metric: incremental R² over the behaviour baseline, with per-subject values and a subject-level bootstrap interval. Report each model's per-subject results; no test-selected layer or readout in headline numbers.

**Confound controls:** stimulus identity (cell-centring, duration and context covariates, identical-stimulus trials only within cells); attention and arousal (pre-stimulus alpha and beta, VEOG blinks, trial index, previous error; pupil is not available); response (windows end before reproduction; reproduction-phase positive control; motor-preparation caveat for the delay period); serial dependence (previous duration and reproduction in baseline); subject identity (LOSO, no test-subject mean, subject-mean-centred metrics as a diagnostic only); order and drift (trial index, within-session blocked cross-validation as sensitivity).

**Interpretation limit.** Reproduction error mixes encoding noise, memory, decision and motor noise, so this does not isolate "subjective time"; predictive success would be descriptive.

## 6. Estimated local compute (extrapolated from this machine's earlier benchmarks; not measured on this data)

| Item | Estimate |
|---|---|
| Raw download | 3 subjects ~2.8 GB; 12 subjects ~11 GB; 27 subjects ~25 GB (sub-001 = 919 MB; others vary with recording length) |
| Preprocessing to 200 Hz, filtered, epoched | ~1-2 min per subject on CPU; derived epochs ~0.4 GB per subject at float32 |
| UBM forward passes | ~660 windows per subject x ~0.1-0.13 s => ~1.2-1.5 min per subject on MPS; 12 subjects ~15-20 min; 27 subjects ~35-45 min |
| Stored UBM features | full token grid, 3 layers fp16: ~2.9 MB per trial => ~23 GB for 12 subjects (too large to keep); region-pooled grid (8 regions x 10 bins x 768 x 3 layers): ~0.37 MB per trial => ~3 GB for 12 subjects |
| RAM | forward passes ~1.5-2.5 GB peak in earlier tests; probes on pooled grids under 4 GB |
| Readouts | ridge or logistic on pooled grids: seconds to minutes per fold; temporal-attention probe: minutes to tens of minutes per fold on CPU/MPS |
| Null tests (later) | within-subject circular shifts or permutations, run only after approval, and only on fixed pre-registered readouts |

## 7. Risks and limitations

- **Aggressive ceiling for effect size.** Behaviour baselines already explain ~27% of error variance; EEG must explain part of the other ~73%, much of which is probably motor and decision noise unrelated to perceived time.
- **Coarse tokens (0.5 s).** UBM may not resolve the sub-second structure that CNV and beta effects occupy; conventional features may win.
- **Response and attention confounds cannot be fully excluded:** the dataset has no pupil or eye tracking documented, so arousal is only proxied; the delay period may contain motor preparation.
- **Scaling and pretraining overlap** both need the same care as the motor pilot.
- **Trial count mismatch** between behaviour rows (605-672) and EEG events (~720) must be reconciled before modelling.
- **Subject-specific central-tendency slopes** are large (in-sample R² 0.25 -> 0.48 when adding subject), so subject-separated evaluation will look worse than within-subject; this is expected, not a bug.
- **Dataset C and F** could provide a second, independent dataset for replication if their access and licences can be verified (not done).

## 8. Contingency if Phase 1 shows no usable signal, or an independent replication is needed

Collect a small dataset with continuous reports: 20-24 adults, auditory or visual intervals at 6 durations, 300+ trials each, on 64-channel EEG with eye tracking (pupil), a post-trial confidence rating, randomised duration order with no repeated duration on consecutive trials, a delayed response (to separate encoding from motor), catch trials without a motor response, and a preregistered window ending before the response cue. Needs ethics approval; not scoped further here.

## 9. Proposed next step (needs your approval)

Stage 1: download 3 subjects (~2.8 GB), reconcile triggers with the behaviour CSV, extract windows, verify channel and montage handling, and run one UBM batch to confirm token layout. Stage 2: expand to 12 subjects. Stage 3: all 27 only if Stage 2 shows a predictive gain over the behaviour baseline.
