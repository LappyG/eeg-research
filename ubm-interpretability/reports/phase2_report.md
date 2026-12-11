# Phase 2 validation — in progress

The original pilot cache used recording-wise robust normalization fitted to held-out recordings by Meta's preprocessing. Its initial LOSO analyses are therefore exploratory and do not satisfy the requested fully train-only normalization. Strict fold-specific model features and the explicitly authorized 1,000 permutations are running; definitive conclusions and their figures will be appended after completion.

Already available under strict subject-disjoint LOSO: majority balanced accuracy 0.500; conventional spectral 0.557; CSP-LDA 0.605. These are subject-mean scores from 12 subjects and remain exploratory. See `docs/phase2_protocol.md` for design and caveats, including time smearing due to zero-phase filtering and imperfect pretraining provenance. No cross-modal or mechanistic intervention has been attempted.
