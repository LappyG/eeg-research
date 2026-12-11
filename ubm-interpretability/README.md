# UBM interpretability pilot

This project uses the locally downloaded Meta Base checkpoint. It is an exploratory study, not a clinical tool. See `docs/model_audit.md` and `docs/experimental_protocol.md` before running it. No biological conclusions have been established. The isolated environment is `.venv`; Meta's source is in `vendor/universal-brain`. Initial validation uses synthetic EEG solely to test computation. A checkpoint must never be inferred from the project name alone.

## Reproduce the pilot

Run commands from this directory. This installation uses a project-local Python 3.12 (your terminal default is unchanged). Install dependencies in a fresh environment; the machine-specific dependency snapshot is excluded. For a fresh clone, install `uv`, then:

```sh
git clone https://github.com/facebookresearch/universal-brain.git vendor/universal-brain
git -C vendor/universal-brain checkout b133c1e81193895b28123179ad37cda6624bb300
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e vendor/universal-brain pytest
export PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python experiments/00_smoke_test.py
.venv/bin/python experiments/download_pilot.py
.venv/bin/python experiments/01_baseline.py
.venv/bin/python experiments/02_layerwise_probing.py
.venv/bin/pytest -q tests
```

The checkpoint must exist at the path in `configs/pilot.yaml`; the locally downloaded Base model is one directory above this project. GPU access may require running outside a restricted sandbox. The cached arrays are per recording under `results/activations` (delete a cache file to recompute after changing settings). Pilot configuration is read from `configs/pilot.yaml`; the smoke test deliberately uses a fixed synthetic input. This is a first-stage pilot, not the full planned nonlinear, cross-modal, or intervention pipeline.

## Phase 2 strict validation

The earlier per-recording-normalized LOSO results are exploratory and violate the later train-only normalization requirement. The correction uses `experiments/11_unscaled_cache.py` followed by `12_strict_features.py` for each of `pretrained`, `11`, `22`, `33`. For each outer/inner training-subject set, this fits per-channel median and IQR on those training subjects only, then extracts all layers with a frozen encoder. This is a deliberate change from the official per-recording normalization. Run on a Mac with MPS accessible; the jobs write atomic per-fold feature files and skip completed files.

`13_strict_evaluate.py pretrained 1000` performs subject-held-out nested layer/C selection and cyclic-shift permutations. Set `UBM_CV_JOBS=3` (or lower for constrained memory). It saves atomic, resumable progress after each permutation and verifies scaler subject metadata. Random-model evaluations use the same command with seed 11, 22, or 33 and permutation count 0. `14_strict_signal_baselines.py` uses unscaled data for its CSP and spectral baselines. `15_strict_nonlinear.py` uses the linear-selected layer for all three probe types. The 16–18 scripts repeat extraction for cue-relative windows; the resulting timing analysis is limited by zero-phase filter smearing. `19_strict_report.py` assembles the report and six figure types only when all required strict outputs exist, including all 1,000 null draws.

The full run takes hours. See `docs/phase2_protocol.md`, `docs/independent_dataset_audit.md`, and `reports/phase2_report.md`. Do not compare preliminary per-recording-normalized UBM scores with strict baselines as if they used the same evaluation.
