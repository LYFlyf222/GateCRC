# Reproduction guide and limitations

## 1. Locate the actual manuscript configuration

Read `configs/final/{llama2,qwen,llama31,evaluation_protocol}.json` and `docs/PARAMETER_PROVENANCE.md`. Null values denote unverified/unreported fields, **not** defaults. Config files were copied unchanged from the prior parameter-audited candidate.

## 2. Obtain third-party resources separately

Review `THIRD_PARTY_NOTICES.md` and `external/THIRD_PARTY_RESOURCES.csv`, obtain the corresponding models and datasets under original terms, and configure only local paths outside the public repository. This archive does not redistribute third-party content or sensitive attacks.

## 3. Inspect algorithm and historical scripts

Algorithm reference: `src/gatecrc/detection/core.py`, `src/gatecrc/intervention/core.py`. Original research scripts: `scripts/legacy/`. Historical scripts may use original assumptions about working directory and import paths. They are retained for traceability rather than represented as a unified tested command.

## 4. Run verified CPU reference tests

`python -m pip install -r requirements-cpu.txt` then `python -m pytest -q`. The package uses `pytest.ini` to expose the `src/` layout.

## 5. GPU reproduction / paper result matching

Not yet validated in this reorganized candidate. Original model weights, learned gate checkpoints, feature extraction, exact sample splits, judge configurations and GPU dependencies may be required. Do not claim all tables are regenerated or available as outputs.

## 6. Mapping

See `docs/PAPER_CODE_MAP.md` for method/script mapping and `docs/RELEASE_LIMITATIONS.md` for outstanding validation.
