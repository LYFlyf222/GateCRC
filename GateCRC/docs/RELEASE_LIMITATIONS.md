# Review and release blockers

1. This restructuring preserves **all prior standalone historical scripts byte-for-byte**, but does not resolve all cross-script imports, original server paths or model-dependent callbacks. No GPU smoke test has been performed.
2. Model-specific learned gate weights are not redistributed in this code-only package. Reproduction requires suitable authorized checkpoints/training reconstruction.
3. The `src/gatecrc/` functions are manuscript-aligned mathematical references; the historical scripts in `scripts/legacy/` are not asserted to call the new reference package.
4. Source and ownership/license review of every historical research script is mandatory before making the repository public. No `LICENSE` is asserted.
5. Third-party resources are catalogued but not bundled. Confirm original publishers' licenses, URLs and exact versions at release time.
6. Historical scripts might contain experiment-stage assumptions that differ from the final paper, and final sample-level re-evaluation has not been completed.
7. No undisclosed model configurations, dataset records, or evaluation scores have been fabricated.
