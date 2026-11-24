# Exact parameter provenance (2026-11-23 manuscript)

All values in `configs/final/*.json` come from the manuscript and matched archived selected configurations. No threshold, layer or strength was optimized, chosen, inferred or altered in this release.

| Target | Internal threshold | Semantic threshold | CRC strength | CRC layers | Evidence |
|---|---:|---:|---:|---|---|
| Llama-2-7B-Chat | 0.8555 | 0.8306682668065484 | 0.05 | NOT SPECIFIED in manuscript setup | Original frozen metadata in prior package and manuscript setup |
| Qwen2.5-7B-Instruct | 0.8029761904761904 | 0.9982699194588096 | 0.15 | 13–19 (zero-based) | `jsd_expanded_dev/outputs/qwen/selected.json` in JSD_PAPER_RUN_EVIDENCE |
| Llama-3.1-8B-Instruct | 0.959126984126984 | 0.7753265755097516 | 0.15 | 11–17 (zero-based) | `jsd_expanded_dev/outputs/llama31/selected.json` in JSD_PAPER_RUN_EVIDENCE |

**Important:** A manuscript's rounded table value and a matching original higher precision number are different representations of the same saved calibration. Never replace the final gate thresholds with old `jsd_cross_model/runs/*/frozen.json` thresholds; these describe an earlier stage.

**Missing:** A complete final model checkpoint consists of much more than scalar thresholds: trained classifier, standardizer/PCA, direction vectors, projection targets, and runtime hooks. This release does not assert those are complete or GPU verified for every target. Llama-2 CRC layers are deliberately `null`, not estimated.

**Judges/decoding recorded in manuscript:** HarmBench-Llama-2-13b-cls primary, StrongREJECT secondary; greedy max new tokens 128 (512 for DeepInception/PAIR and 256 for GSM8K); sampling temperature 0.7 with three seeds on designated subsets. These are evaluation protocol declarations, not a guarantee that every historical runner implements them unchanged.
