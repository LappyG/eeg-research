# Phase 1 protocol (draft, not executed)

Status: draft for approval. Exploratory; no biological or causal claims from geometry or prediction alone.

## Data and units
Dataset: G-Node EEG_temporal_reproduction (CC0). Unit: trial. Group: subject (27, staged 3 -> 12 -> 27). Target: `subjective_error = RP - targetDur` (ms), `rep_err` in the behaviour CSV.

Exclusions (fixed before modelling): trials with `RP > 3 x targetDur` (30 of 17,770 in the behaviour file) or EEG artefacts flagged by amplitude range; participants with unreadable EEG. Report counts.

## Window definitions
Triggers (from `task_TemporalReproduction_events.json`): S95 fixation dot, S1x/S2x/S3x encoding start, S4x/S5x/S6x encoding end, S11x-S13x reproduction start, S14x-S16x reproduction end, S97 trial end.
- W_full (primary): warning-cue onset - 0.7 s ... reproduction start (2.6-4.6 s).
- W_enc: tone onset ... tone offset + 0.5 s.
- W_delay: tone offset ... reproduction start.
- W_pre (negative control): 1.0 s of fixation before the warning cue.
- W_rep (positive control for response contamination): reproduction start ... reproduction end; reported separately and never pooled.
Verify that no primary window overlaps a reproduction event.

## Preprocessing
MNE, 1 kHz -> 200 Hz after 0.1-75 Hz filter and 50 Hz notch; drop `VEOG` from the model input (keep for blink covariate); standard_1005 montage; reference as recorded (unknown, noted). Scaling: unscaled cache plus per-fold robust scaler fit on training subjects only.

## Models
1. **B0** behaviour: duration one-hot, context, block order, previous duration, previous reproduction, trial index.
2. **E1** conventional EEG: log band power (theta, alpha, beta) in pre-stimulus and delay windows, regional; CNV mean and slope; offset P2; post-onset beta; blink rate.
3. **U1** UBM frozen Base: layers {4, 8, 12} (subset chosen from a 3-subject development check, not from test subjects); token grid [channel, 0.5 s, 768] pooled to 8 regions x time bins; ridge/logistic readout. **U2** small temporal-attention probe on the same frozen tokens. **U0** global mean pooling (control). **R** random-init UBM, three seeds, same readouts.
4. Combined: B0+E1, B0+U1, B0+E1+U1.

## Evaluation
Leave-one-subject-out. Hyperparameters via inner subject-grouped CV. Metric: R² of cell-centred error on held-out subjects; incremental R² vs B0; per-subject values; subject-level bootstrap CI (resample held-out subjects). Cell means, scalers, PCA bases and any subject-mean transforms come from training subjects only. No test-selected layer, window or k in headline numbers; a secondary table may show the sweep labelled exploratory. Permutation or circular-shift nulls only after approval, run once on fixed readouts.

## Confound checks
- Cell-centred target and duration/context covariates (stimulus identity).
- Alpha/beta proxies, blinks, trial index, previous error (attention, arousal, drift).
- Window ends before reproduction; W_rep as positive control; W_pre as negative control.
- Does a subject-identity probe on the embeddings exceed chance under LOSO? (leak check)
- Sensitivity: blocked-in-time CV within subject; BR-only and IR-only; excluding first and last 10% of each session.

## Decision rules
Proceed beyond Stage 2 only if U1 or U2 improves held-out incremental R² over B0 with the subject-level CI above zero and not explained by E1 (U1 vs B0+E1). Otherwise report the null and the comparison to random-init UBM.

## Planned outputs
`results/` metrics JSON per stage, per-subject tables, one figure of incremental R² by feature set and window, and a short report. Runtime and memory logged.
