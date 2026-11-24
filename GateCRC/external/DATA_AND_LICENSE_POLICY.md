# Third-party data, models, code and redistribution policy

This public-source candidate **does not contain** third-party benchmark text, jailbreak prompts, raw model answers, per-sample human ratings, model/tokenizer weights, judge model weights, external datasets, historical NPZ representations, or vendor source snapshots. `THIRD_PARTY_RESOURCES.csv` names the assets referenced by the manuscript and states their methodological roles and acquisition approach.

## Reproduction without redistribution

1. Obtain each model, dataset and scoring dependency **independently** from its original publisher, and read its current license, acceptable-use restrictions and terms before use. There is no bundled download script, mirror or prepackaged copy.
2. Record local paths in a private copy of `LOCAL_PATHS.example.json`; do not commit that copy. Use the frozen model parameters under `configs/final/` and manuscript-defined sample selection. Where the original exact sample IDs are not publicly included, full row-for-row replication is not claimed.
3. Evaluation requires original attack/benign records, authorized judge weights and a compatible GPU environment. A pass of CPU unit tests does **not** demonstrate paper-level replication.
4. Never publish raw harmful prompts, third-party datasets, response logs or pretrained weights merely because they exist in historical experiment archives.
5. Do not claim open licenses for work by external authors. `THIRD_PARTY_RESOURCES.csv` is **attribution and methodology**, not a legal permission to download, process or redistribute anything.

## Code ownership

`gatecrc/core.py` is a research-method reference. All recovered historical `implementations/` scripts should be reviewed and signed off by the actual authors before distribution; extracted code includes experiment-specific adaptations and may have external provenance. The external reproduction modules, vendor/legacy runtime and third-party-baseline modules from the prior internal bundle are intentionally omitted. **No blanket LICENSE is granted or included** until ownership is confirmed.

## Privacy and safety

Original attack prompts, sample IDs combined with raw private rows, human-review raw outputs, credentials and absolute user-specific runtime paths are excluded. Do not upload a generated local path configuration. The inspection report describes static scan coverage and residual limitations.
