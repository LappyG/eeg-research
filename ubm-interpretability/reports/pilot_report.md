# Pilot report

## Validation

Meta's Base EEG encoder loaded and ran locally on CPU and Apple M5 MPS. See `results/metrics/smoke_test.json` and `docs/model_audit.md`. Synthetic data was used only as a software check. One real public EEG recording was processed by the official preprocessing pipeline and produced finite outputs.

## Subject-disjoint EEG pilot

PhysioNet EEG motor execution, subjects 1–12, runs 3/7/11: 540 four-second task windows, 273 left and 267 right. Subjects 1–8 trained the logistic probes (360 windows), subjects 9–10 were reserved for validation (90; not used for tuning), and subjects 11–12 were held out for testing (90). Frozen Base transformer block outputs were averaged over signal tokens, excluding the four register tokens. The conventional baseline uses per-channel band powers and a logistic classifier; scaling is fitted on training data only.

Held-out balanced accuracy: majority 0.500, spectral 0.551, and 12 linear probes ranged 0.507–0.607. The highest observed was layer 4 (0.607; held-out subjects individually 0.623 and 0.574). Layer 4 was selected retrospectively by its test score, so it is not an unbiased estimate of a selected layer's performance. One subject-preserving random-label control produced 0.558 at that layer, and other control layers reached 0.654, illustrating substantial instability under this tiny split. The two-subject bootstrap intervals in the CSV are descriptive only and cannot provide meaningful population coverage. AUROC, macro F1 and per-subject values are in `results/metrics/pilot_metrics.csv`.

These results do not demonstrate hierarchical cognitive encoding or reliable superiority over spectral features. The dataset appears in the extended pretraining configuration; overlap with this release and these participants is unknown. Left/right visual cues and executed movements are confounded. Standard montage coordinates are approximations; four-second windows differ from the eight-second pretraining window. No random-weight model baseline, independent dataset, or significance-corrected comparison has yet been run.

## Open research questions

No nonlinear probes, cross-modal dataset, transfer tests or causal interventions have been run. Therefore no conclusion is supported about nonlinear advantages, modality-independent alignment, or causal relevance inside the model. Even a later successful intervention would concern the artificial model, not biological causality. A larger project would need more held-out subjects, pretraining-disjoint data, matched conditions across devices, stronger controls and prespecified comparisons.
