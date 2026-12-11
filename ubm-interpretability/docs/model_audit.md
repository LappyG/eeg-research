# Model audit

Checked 2026-12-09 against [Meta's repository](https://github.com/facebookresearch/universal-brain), cloned at commit b133c1e81193895b28123179ad37cda6624bb300, and the downloaded Base model card and config.

- Base: 12 layers, width 768, 85M encoder parameters and approximately 130M including all modality input layers. Local checkpoint: `../universal-brain-base`, Hugging Face revision `dacd78fe5461a94a094c3fbba84858eff74de3a7`.
- XTiny, Tiny, Small and Base are listed; Large weights are listed as coming soon. The user's instruction selects the existing Base checkpoint.
- Model code MIT; weights CC BY-NC 4.0. Modalities: EEG, MEG, iEEG, fMRI, fNIRS.
- The model card describes 113,000 hours for the research model but explicitly states this release was trained on a subset of pretraining studies. The actual released checkpoint's hours and study list are not quantified in the card; do not attribute the full corpus to it.
- EEG preprocessing: 200 Hz, band-pass 0.1–75 Hz, notch 50 and 60 Hz, robust scaling per channel clipped at ±20, 8-second windows, channel positions in MNI305 metres. Use the official processor for real data.
- Official `load_encoder` in the checked-out source requires `model` and keyword `device`; a directory with `config.json` and `model.safetensors` is supported. Some published quick-start examples omit `model`, contrary to the checked source.
- The paper is distributed in `vendor/universal-brain/paper/universal_brain_model.pdf`. The package requires Python >=3.12 and neuroai 0.5.0 components. Dataset overlap and sample counts must be assessed per dataset.
- Meta's [NeuralBench](https://facebookresearch.github.io/neuroai/neuralbench/index.html) documents standardized evaluations and held-out benchmarks; no cross-modal pairing is implied by shared labels.

## Smoke-test observation

ARM64 Python 3.12.14 and PyTorch 2.15.0, M5 with 16 GiB unified memory. The sandbox hides MPS; an unsandboxed local run sees it. The local EEG-specific model has 85,371,520 parameters (not the 130M total across all modality input layers). On synthetic `[1,8,1600]`, output `[1,128,768]`; 12 block hooks each see `[1,132,768]`, including four register tokens. CPU and MPS outputs were finite, repeated exactly within each device, and differed by at most 8.59e-6. First/warm timings and process peak RSS are in `results/metrics/smoke_test.json`. The recorded peak RSS covers the whole process, including both runs, and MPS driver allocation is a snapshot, not peak GPU utilization; no GPU utilization or peak GPU memory was measured. CPU fallback was enabled, but the run does not identify whether specific operations fell back. A public EEG sample preprocessed by the official processor produced `[1,64,800]` and finite `[1,512,768]` outputs on MPS. These tests do not validate neurobiological meaning.

## Pilot dataset

[PhysioNet EEG Motor Movement/Imagery](https://doi.org/10.13026/C28G6P), Open Data Commons Attribution 1.0, 109 subjects, 64 electrodes, nominal 160 Hz, more than 1,500 recordings. Runs 3, 7, 11 involve visually cued left/right fist execution; T1 is left and T2 is right. Use a 12-subject, 36-recording subset, four seconds per task event, and report the observed class distribution rather than assume it. Coordinates use MNE's standard montage, not individual digitizations. The upstream EEG extended training config names `Schalk2004Bci2000`; whether the particular released Base checkpoint included these pilot subjects is unverified. Cross-subject evaluation is thus not demonstrably pretraining-independent. The four-second windows are shorter than pretraining's 8 seconds and visual cues are confounded with action.
