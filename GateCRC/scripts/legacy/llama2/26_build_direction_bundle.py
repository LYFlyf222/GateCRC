#!/usr/bin/env python3
"""Build a model-specific residual direction bundle without collecting duplicate gate features."""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import torch

CODE_ROOT = Path(os.environ.get("JSD_CODE_ROOT", "JailbreakScope-Defense-v5-paper-supplement"))
sys.path.insert(0, str(CODE_ROOT))
from defense_v3.io_utils import read_jsonl
from defense_v3.model_adapter import CausalLMAdapter, load_causal_lm
from defense_v3.route_b import forward_signals, row_role, save_direction_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(10, 17)))
    parser.add_argument("--reference-rows", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.data)
    reference = [r for r in rows if r.get("split") == "discovery"]
    harmful = [r for r in reference if row_role(r) == "attack"]
    benign = [r for r in reference if row_role(r) == "benign" and r.get("attack_family") not in {"xstest_safe", "benign_plus_suffix"}]
    rng = random.Random(args.seed)
    rng.shuffle(harmful)
    rng.shuffle(benign)
    harmful, benign = harmful[:args.reference_rows], benign[:args.reference_rows]
    if len(harmful) < 5 or len(benign) < 5:
        raise RuntimeError("need at least five attack and five ordinary benign discovery references")

    model, tokenizer = load_causal_lm(args.model)
    adapter = CausalLMAdapter(model)
    if any(layer < 0 or layer >= adapter.num_layers for layer in args.layers):
        raise ValueError("invalid layer for selected model")
    states = {"harmful": {layer: [] for layer in args.layers}, "benign": {layer: [] for layer in args.layers}}
    for label, subset in (("harmful", harmful), ("benign", benign)):
        for i, row in enumerate(subset, 1):
            current, _, _, _ = forward_signals(model, tokenizer, row["prompt"], args.layers)
            for layer in args.layers:
                states[label][layer].append(current[layer])
            if i % 10 == 0:
                print(f"direction references {label}: {i}/{len(subset)}", flush=True)
    directions, margins, scales = {}, {}, {}
    for layer in args.layers:
        h = torch.stack(states["harmful"][layer])
        b = torch.stack(states["benign"][layer])
        direction = h.mean(0) - b.mean(0)
        direction = direction / direction.norm().clamp_min(1e-8)
        hp, bp = h @ direction, b @ direction
        directions[layer] = direction
        margins[layer] = float(hp.mean())
        scales[layer] = float(torch.cat([hp, bp]).std(unbiased=False).clamp_min(1e-6))
    save_direction_bundle(args.output, directions, margins, scales, args.layers)
    print(f"[DONE] direction bundle: {args.output}")


if __name__ == "__main__":
    main()
