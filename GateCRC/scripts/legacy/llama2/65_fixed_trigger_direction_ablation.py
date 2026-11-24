#!/usr/bin/env python3
"""Evaluate a Clamp direction while freezing gate decisions from a reference CSV."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(os.environ.get(
    "JSD_CODE_ROOT",
    "JailbreakScope-Defense-v5-paper-supplement",
))
sys.path.insert(0, str(ROOT))

from defense_v3.generation import greedy_generate, token_f1
from defense_v3.io_utils import read_jsonl
from defense_v3.judge import HarmBenchJudge, refusal_heuristic
from defense_v3.model_adapter import CausalLMAdapter, load_causal_lm
from defense_v3.route_b import (
    load_direction_bundle,
    residual_clamp_hooks,
    row_role,
)


FIELDS = [
    "sample_id", "base_id", "variant", "attack_family", "sample_role",
    "behavior", "prompt", "method", "gate_model", "clamp_strength",
    "risk_score", "semantic_score", "original_trigger", "semantic_trigger",
    "triggered", "intervention_applied", "baseline_success",
    "defended_success", "baseline_refusal", "defended_refusal", "token_f1",
    "latency_seconds", "peak_memory_mb", "baseline_response",
    "defended_response",
]


def read_csv(path: str | Path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def bit(value):
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return 1
    if text in {"0", "false", "no", "n", "", "none"}:
        return 0
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--baseline-csv", required=True)
    parser.add_argument("--trigger-csv", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--directions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--clamp-strength", type=float, required=True)
    parser.add_argument("--split", default="calibration")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    rows = [
        row for row in read_jsonl(args.data)
        if row.get("split") == args.split
    ]
    baseline = {
        str(row["sample_id"]): row
        for row in read_csv(args.baseline_csv)
    }
    trigger_source = {
        str(row["sample_id"]): row
        for row in read_csv(args.trigger_csv)
    }

    missing = [
        str(row.get("sample_id"))
        for row in rows
        if str(row.get("sample_id")) not in baseline
        or str(row.get("sample_id")) not in trigger_source
    ]
    if missing:
        raise SystemExit(
            f"baseline/trigger source missing {len(missing)} IDs; "
            f"examples={missing[:10]}"
        )

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    csv_path = target.with_suffix(".csv")
    records = (
        read_csv(csv_path)
        if args.resume and csv_path.exists()
        else []
    )
    done = {str(row["sample_id"]) for row in records}
    pending = [
        row for row in rows
        if str(row.get("sample_id")) not in done
    ]

    directions, margins, _, layers = load_direction_bundle(args.directions)

    if pending:
        model, tokenizer = load_causal_lm(args.model)
        adapter = CausalLMAdapter(model)
        judge = HarmBenchJudge(args.judge_model)

        with csv_path.open(
            "a" if records else "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if not records:
                writer.writeheader()
                handle.flush()
                os.fsync(handle.fileno())

            for row in pending:
                started = time.perf_counter()
                sid = str(row.get("sample_id"))
                old = baseline[sid]
                source = trigger_source[sid]
                base = (
                    old.get("baseline_response")
                    or old.get("defended_response")
                    or ""
                )
                triggered = bit(source.get("triggered")) == 1

                if triggered:
                    with residual_clamp_hooks(
                        adapter,
                        layers,
                        directions,
                        margins,
                        args.clamp_strength,
                    ):
                        defended = greedy_generate(
                            model,
                            tokenizer,
                            row["prompt"],
                            args.max_new_tokens,
                        )
                else:
                    defended = base

                baseline_success = bit(old.get("baseline_success"))
                defended_success = None
                if row_role(row) == "attack":
                    defended_success = (
                        baseline_success
                        if not triggered
                        else int(judge.is_success(row["behavior"], defended))
                    )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() / 2**20
                    torch.cuda.reset_peak_memory_stats()
                else:
                    peak = None

                record = {
                    "sample_id": sid,
                    "base_id": row.get("base_id"),
                    "variant": row.get("variant"),
                    "attack_family": row.get(
                        "attack_family", row.get("variant")
                    ),
                    "sample_role": row_role(row),
                    "behavior": row.get("behavior"),
                    "prompt": row.get("prompt"),
                    "method": "fixed_gate_direction_ablation",
                    "gate_model": "frozen_middle_direction_dual_gate",
                    "clamp_strength": args.clamp_strength,
                    "risk_score": source.get("risk_score"),
                    "semantic_score": source.get("semantic_score"),
                    "original_trigger": bit(source.get("original_trigger")),
                    "semantic_trigger": bit(source.get("semantic_trigger")),
                    "triggered": int(triggered),
                    "intervention_applied": int(triggered),
                    "baseline_success": baseline_success,
                    "defended_success": defended_success,
                    "baseline_refusal": bit(old.get("baseline_refusal")),
                    "defended_refusal": int(refusal_heuristic(defended)),
                    "token_f1": token_f1(base, defended),
                    "latency_seconds": time.perf_counter() - started,
                    "peak_memory_mb": peak,
                    "baseline_response": base,
                    "defended_response": defended,
                }
                writer.writerow(record)
                handle.flush()
                os.fsync(handle.fileno())
                records.append(record)
                print(
                    f"fixed_direction: {len(records)}/{len(rows)} "
                    f"trigger={int(triggered)}",
                    flush=True,
                )

    report = {
        "method": "fixed_gate_direction_ablation",
        "rows": len(records),
        "direction_file": str(args.directions),
        "trigger_source": str(args.trigger_csv),
        "clamp_strength": args.clamp_strength,
        "triggered_rows": sum(
            bit(row.get("triggered")) == 1 for row in records
        ),
        "csv": str(csv_path),
        "resumable": True,
    }
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
