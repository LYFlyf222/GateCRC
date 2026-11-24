# GateCRC — manuscript-aligned code-only repository layout

**Status:** author review candidate; not yet authorized for public release or certified one-click reproduction.

## Contents

- `src/gatecrc/detection/`: two-gate OR decision and weighted internal score reference functions
- `src/gatecrc/intervention/`: one-sided CRC projection-gap reference functions
- `src/gatecrc/inference/`: planned model-dependent integration boundary (not falsely advertised as complete)
- `configs/final/`: original paper-matched frozen parameter JSON, **unchanged**
- `data/`: external datasets, access instructions, no data payloads
- `scripts/legacy/`: unmodified research scripts grouped by original role (`llama2`, `cross_model`, `calibration`, `experiments`, `metrics`)
- `evaluation/`: reference metrics code from previous candidate (see below)
- `results/`: policy and entrypoint for publishable aggregate results; no private output rows
- `analysis/`: index of existing statistical tools
- `tests/`: original CPU tests, with new `src`-layout test settings
- `docs/`: paper-to-code map, parameter provenance and outstanding blockers
- `external/`: third-party resource inventory, exclusion policy and blank paths template

## CPU test

```bash
python -m pip install -r requirements-cpu.txt
python -m pytest tests -q
```

## Third-party inputs

No external datasets, model weights, raw attacks or judge transcripts are included. Consult `THIRD_PARTY_NOTICES.md` and `external/THIRD_PARTY_RESOURCES.csv`.

## Reproduction status

The paper's frozen configuration files are not modified; incomplete configuration fields remain null. Historical scripts need their original dependencies and have **not** been verified as an integrated runnable training/inference pipeline after reshuffling. See `REPRODUCIBILITY.md` and `docs/RELEASE_LIMITATIONS.md`.

**License pending:** no `LICENSE` has been chosen or granted. Do not publicly post before author rights review.
