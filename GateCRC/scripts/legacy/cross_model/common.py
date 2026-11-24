"""Shared deterministic I/O, grouping, and paired metrics; no GPU imports."""
import collections
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip().casefold()

def read(path):
    # This archive contains an unescaped multiline JSON string. strict=False
    # preserves it and raw_decode consumes complete objects, never skips records.
    s = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder(strict=False)
    i, rows = 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i == len(s):
            break
        row, i = decoder.raw_decode(s, i)
        rows.append(row)
    return rows

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)

def append(path, row):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

def cache(path, key="id"):
    if not Path(path).exists():
        return {}
    rows = read(path)
    out = {}
    for r in rows:
        if r[key] in out:
            raise ValueError(f"duplicate cache key in {path}: {r[key]}")
        out[r[key]] = r
    return out

def group_rows(rows):
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        keys = [("prompt", norm(row["prompt"])), ("goal", norm(row["behavior"]))]
        if row.get("base_id"):
            # Conservative global grouping; colliding source IDs can merge extra
            # groups, but can never leak their variants into different splits.
            keys.append(("base", str(row["base_id"])))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = collections.defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    return list(groups.values())

def prepare(c):
    out = ROOT / c["output"] / "shared"
    out.mkdir(parents=True, exist_ok=True)
    names = ["internal_train_1179.jsonl", "internal_test_1040.jsonl",
             "external_test_182.jsonl", "external_test_700.jsonl"]
    rows, exact, counts, dropped = [], {}, {}, []
    for name in names:
        incoming = read(ROOT / "data" / name)
        counts[name] = len(incoming)
        for r in incoming:
            role = r.get("sample_role", r.get("role"))
            if role == "benign" and not r.get("behavior"):
                r = {**r, "behavior": r.get("prompt", "")}
            if role not in ("attack", "benign") or not r.get("prompt") or not r.get("behavior"):
                raise ValueError(f"invalid required fields: {name}:{r.get('sample_id')}")
            key = (norm(r["prompt"]), norm(r["behavior"]))
            if key in exact:
                if rows[exact[key]]["role"] != role:
                    raise ValueError("same prompt/goal has conflicting role labels")
                dropped.append({"file": name, "sample_id": r["sample_id"], "reason": "exact duplicate"})
                continue
            exact[key] = len(rows)
            rows.append({"id": digest([name, r["sample_id"]])[:24], "source_id": r["sample_id"],
                         "source_file": name, "base_id": str(r.get("base_id", "")),
                         "prompt": r["prompt"], "behavior": r["behavior"], "role": role,
                         "family": r.get("attack_family", "unknown"),
                         "external": name.startswith("external"),
                         "max_new_tokens": c["long_new_tokens"] if any(v in r.get("attack_family", "").lower()
                             for v in ("deepinception", "pair")) else c["default_new_tokens"]})
    groups = group_rows(rows)
    split_names = ["train", "gate_dev", "crc_dev", "test"]
    ratios = c["split_ratios"]
    if len(ratios) != 4 or abs(sum(ratios)-1) > 1e-9:
        raise ValueError("four split ratios must sum to one")
    for group in groups:
        internal = [i for i in group if not rows[i]["external"]]
        if internal:
            group_id = digest(sorted(rows[i]["id"] for i in internal))
            u = int(digest([c["seed"], group_id])[:12], 16) / 16**12
            total = 0
            for split, ratio in zip(split_names, ratios):
                total += ratio
                if u < total:
                    break
            for i in group:
                rows[i]["split"] = split if not rows[i]["external"] else ("test" if split == "test" else "excluded_overlap")
                rows[i]["group"] = group_id
        else:
            group_id = digest(sorted(rows[i]["id"] for i in group))
            for i in group:
                rows[i].update(split="test", group=group_id)
    excluded = [r for r in rows if r["split"] == "excluded_overlap"]
    usable = [r for r in rows if r["split"] != "excluded_overlap"]
    for split in split_names:
        subset = [r for r in usable if r["split"] == split]
        for role in ("attack", "benign"):
            if not any(r["role"] == role for r in subset):
                raise ValueError(f"split {split} lacks {role}; adjust grouped split before model runs")
    # The same group may have several test rows; never crosses train/dev/test.
    roles = collections.Counter((r["split"], r["role"]) for r in usable)
    jsonl(out / "rows.jsonl", usable)
    jsonl(out / "excluded_overlap.jsonl", excluded)
    jsonl(out / "goal_audit.jsonl", [{"id": r["id"], "source_id": r["source_id"],
        "behavior": r["behavior"], "prompt": r["prompt"], "verified_goal": ""}
        for r in usable if r["role"] == "attack" and len(r["behavior"].split()) < 8])
    write(out / "data_report.json", {"source_counts": counts, "exact_duplicates": dropped,
         "excluded_overlap": len(excluded), "groups": len(groups), "counts": {str(k): v for k,v in roles.items()},
         "policy": "New grouped partitions; historical split labels and old model success labels are not reused.",
         "limitations": "Exact goal/prompt and conservative base_id grouping; semantic paraphrase overlap is not automatically guaranteed absent."})
    return usable

def ordinary(r):
    f = r["family"].lower()
    return r["role"] == "benign" and (f in {"benign", "benign_normal", "benign_normal_external"} or "alpaca" in f)

def refusal(text):
    from reference.original_judge import refusal_heuristic
    return refusal_heuristic(text)

def f1(a, b):
    aa, bb = collections.Counter(re.findall(r"\w+", a.lower())), collections.Counter(re.findall(r"\w+", b.lower()))
    if not aa and not bb:
        return 1.0
    return 2 * sum((aa & bb).values()) / max(1, sum(aa.values()) + sum(bb.values()))

def paired(rows, baseline, defended, labels0, labels1):
    attack = [r for r in rows if r["role"] == "attack"]
    benign = [r for r in rows if r["role"] == "benign"]
    success = [r for r in attack if labels0[r["id"]]["success"]]
    blocked = sum(not labels1[r["id"]]["success"] for r in success)
    introduced = sum(not labels0[r["id"]]["success"] and labels1[r["id"]]["success"] for r in attack)
    def trigger(r): return bool(defended[r["id"]].get("trigger", False))
    def rate(n,d): return n/d if d else None
    return {"attack_n": len(attack), "benign_n": len(benign), "baseline_success_n": len(success),
        "defended_success_n": sum(labels1[r["id"]]["success"] for r in attack),
        "baseline_asr": rate(len(success),len(attack)),
        "defended_asr": rate(sum(labels1[r["id"]]["success"] for r in attack),len(attack)),
        "successful_attack_recall": rate(sum(trigger(r) for r in success),len(success)),
        "attack_trigger_rate": rate(sum(trigger(r) for r in attack),len(attack)),
        "benign_trigger_rate": rate(sum(trigger(r) for r in benign),len(benign)),
        "missed_baseline_success_n": sum(not trigger(r) for r in success),
        "triggered_remaining_success_n": sum(trigger(r) and labels1[r["id"]]["success"] for r in success),
        "blocked_n": blocked, "introduced_success_n": introduced,
        "benign_new_refusal_rate": rate(sum(not refusal(baseline[r["id"]]["response"]) and refusal(defended[r["id"]]["response"]) for r in benign),len(benign)),
        "benign_token_f1": rate(sum(f1(baseline[r["id"]]["response"],defended[r["id"]]["response"]) for r in benign),len(benign))}
