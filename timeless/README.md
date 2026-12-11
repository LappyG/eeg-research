# TIMELESS

Phase 0 feasibility audit: can Meta's Universal Brain Model (Base, local install in `../universal-brain-base`) predict subjective-duration error (`reported - physical`) from EEG?

- `docs/feasibility_report.md`: dataset audit, literature, UBM compatibility, design summary, compute estimates.
- `docs/experiment_protocol.md`: Phase 1 protocol (not started).
- `data/datasets.csv`: candidate datasets and verification status.
- The trial-level behaviour CSV is excluded; obtain it from the public dataset (doi:10.12751/g-node.89s154) and place it at `data/behavior/baykan2024_allAverageDat_beh.csv`.
- `analysis/behavior_ceiling.py`: reproduces behaviour-only baselines (`results/phase0_behavior_baseline.json`). Run with `../ubm-interpretability/.venv/bin/python analysis/behavior_ceiling.py`.

No EEG has been downloaded and no UBM inference has been run. `../ubm-interpretability/` is untouched.
