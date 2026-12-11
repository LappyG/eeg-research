# EEG research: UBM interpretability and TIMELESS

Exploratory code and research notes for two EEG projects using Meta's Universal Brain Model (UBM). These studies are not clinical tools and do not establish biological conclusions.

- [UBM interpretability pilot](ubm-interpretability/README.md) contains decoding, validation, representation analysis, protocols and reports. See its phase 2 protocol for limitations of the earlier exploratory results.
- [TIMELESS](timeless/README.md) contains a feasibility study and a behavior-only baseline for subjective duration. Its proposed EEG experiment had not started at the time of the audit.

## Setup and data

The interpretability project requires Python 3.12, the upstream [Universal Brain code](https://github.com/facebookresearch/universal-brain), the separately obtained [Base model](https://huggingface.co/facebook/universal-brain-base), and public PhysioNet EEG data. Follow its README and check the data and model terms before use. The scripts and reports refer to generated results that are not included here.

The TIMELESS baseline requires pandas, NumPy, scikit-learn and a behavioral CSV from the dataset identified in its README. Participant-level data are not included. Paths in the project READMEs describe the original relative layout; adjust them to your installation.

Model weights, raw data, participant-level derived arrays, logs, local environments, third-party source copies and machine-specific dependency snapshots are excluded. No blanket license is asserted for this collection; upstream code, model weights and datasets retain their own terms. The upstream model card identifies the Base model as CC BY-NC 4.0.
