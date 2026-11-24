#!/usr/bin/env python3
"""Collect frozen Llama prompt embeddings for the semantic safety gate."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("JSD_CODE_ROOT", "JailbreakScope-Defense-v5-paper-supplement"))
sys.path.insert(0, str(ROOT))
from defense_v3.io_utils import read_jsonl
from defense_v3.model_adapter import load_causal_lm
from defense_v3.route_b import row_role


def parse_layers(text: str, n_hidden_states: int) -> list[int]:
    layers = []
    for item in text.split(","):
        layer = int(item.strip())
        if layer < 0:
            layer = n_hidden_states + layer
        if not 0 <= layer < n_hidden_states:
            raise ValueError(f"hidden-state layer {item} out of range 0..{n_hidden_states-1}")
        layers.append(layer)
    return layers


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--layers", default="16,24,-1")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    rows = read_jsonl(a.data)
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.npz")
    embeddings: list[list[float]] = []
    start = 0
    if a.resume and partial.exists():
        old = np.load(partial, allow_pickle=True)
        old_ids = old["sample_id"].astype(str).tolist()
        expected = [str(r.get("sample_id", "")) for r in rows[: len(old_ids)]]
        if old_ids != expected:
            raise RuntimeError("semantic partial checkpoint does not match current data")
        embeddings = old["features"].astype(np.float32).tolist()
        start = len(embeddings)
        print(f"[RESUME] recovered={start} pending={len(rows)-start}", flush=True)

    model, tokenizer = load_causal_lm(a.model)
    model.eval()
    device = next(model.parameters()).device
    selected_layers = None
    begun = time.time()
    for i in range(start, len(rows)):
        prompt = str(rows[i]["prompt"])
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=a.max_length,
            add_special_tokens=True,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            out = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden = out.hidden_states
        if selected_layers is None:
            selected_layers = parse_layers(a.layers, len(hidden))
            print(f"[LAYERS] {selected_layers}; hidden_size={hidden[0].shape[-1]}", flush=True)
        mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"]))[0].bool()
        parts = []
        for layer in selected_layers:
            h = hidden[layer][0][mask].float()
            parts.append(h.mean(dim=0).cpu().numpy())
        embeddings.append(np.concatenate(parts).astype(np.float32).tolist())
        done = i + 1
        if done % 10 == 0 or done == len(rows):
            speed = (done - start) / max(time.time() - begun, 1e-9)
            eta = (len(rows) - done) / max(speed, 1e-9)
            print(f"semantic features: {done}/{len(rows)} | {speed:.2f} rows/s | ETA {eta/60:.1f} min", flush=True)
        if done % 25 == 0 or done == len(rows):
            subset = rows[:done]
            np.savez_compressed(
                partial,
                features=np.asarray(embeddings, dtype=np.float32),
                sample_id=np.asarray([r.get("sample_id", "") for r in subset]),
                layers=np.asarray(selected_layers, dtype=int),
            )

    np.savez_compressed(
        target,
        features=np.asarray(embeddings, dtype=np.float32),
        sample_id=np.asarray([r.get("sample_id", "") for r in rows]),
        base_id=np.asarray([r.get("base_id", "") for r in rows]),
        split=np.asarray([r.get("split", "") for r in rows]),
        variant=np.asarray([r.get("variant", "") for r in rows]),
        role=np.asarray([row_role(r) for r in rows]),
        family=np.asarray([r.get("attack_family", r.get("variant", "")) for r in rows]),
        layers=np.asarray(selected_layers, dtype=int),
        max_length=np.asarray(a.max_length),
    )
    partial.unlink(missing_ok=True)
    print(f"[DONE] {target} rows={len(rows)} shape={np.asarray(embeddings).shape}", flush=True)


if __name__ == "__main__":
    main()
