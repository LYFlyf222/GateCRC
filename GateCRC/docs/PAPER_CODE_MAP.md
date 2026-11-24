# Paper-to-code map (verified locations, not execution guarantees)

| Manuscript element | Present location | Evidence level |
|---|---|---|
| OR combination of two gate scores | `src/gatecrc/detection/core.py::dual_gate` | Reference math, unit-tested |
| Internal rank fusion | `src/gatecrc/detection/core.py::internal_rank_fusion` | Reference math, unit-tested |
| Conditional residual clamping | `src/gatecrc/intervention/core.py` | Reference NumPy/Torch math; GPU end-to-end not tested |
| Llama-2 gate train/features | `scripts/legacy/llama2/26_build_direction_bundle.py`, `35_train_gate_v4.py`, `45_build_gate_v41_balanced_features.py` | Historical scripts, unaltered |
| Llama-2 semantic gate | `scripts/legacy/llama2/60_collect_semantic_features.py`, `61_train_semantic_gate.py` | Historical scripts, unaltered |
| Llama-2 inference/CRC | `scripts/legacy/llama2/63_dual_gate_clamp_reuse_baseline.py` | Historical script, original dependencies needed |
| Cross-model processing | `scripts/legacy/cross_model/` | Historical scripts |
| Cross-model calibration | `scripts/legacy/calibration/calibrate.py` | Historical scripts |
| Adaptive study | `scripts/legacy/experiments/adaptive_v2.py`, `llama2_e06.py` | Historical scripts |
| Metrics and statistical analysis | `scripts/legacy/metrics/`, `scripts/legacy/experiments/statistics_v2.py`, `analysis/README.md` | Historical scripts |
| Published frozen parameters | `configs/final/` | Preserved byte-for-byte from prior candidate |
| Third-party resource naming/acquisition | `external/THIRD_PARTY_RESOURCES.csv`, `THIRD_PARTY_NOTICES.md` | Documentation only |

This is a directory reorganization, not a claim of fresh end-to-end reproducibility. No unknown parameter, model path, sample ID, judge version or trained artifact has been invented.
