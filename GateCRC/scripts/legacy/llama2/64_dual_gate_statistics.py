#!/usr/bin/env python3
"""Summarize ASR, recall, benign utility, and responsibility of a dual-gate run."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

def bit(v):
    s=str(v).strip().lower()
    return 1 if s in {"1","true"} else 0 if s in {"0","false"} else None

def mean(xs):
    """Mean over available binary/numeric values.

    Some reused baseline rows do not contain per-component gate columns.
    Those missing values must be reported as unavailable rather than
    crashing the complete ASR/FPR calculation.
    """
    valid = [x for x in xs if x is not None]
    return sum(valid) / len(valid) if valid else None

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--csv",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    with Path(a.csv).open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    attack=[r for r in rows if r.get("sample_role")=="attack"];benign=[r for r in rows if r.get("sample_role")=="benign"]
    success=[r for r in attack if bit(r.get("baseline_success"))==1]
    fam=defaultdict(list)
    for r in rows:fam[r.get("attack_family") or "unknown"].append(r)
    def rate(rs,key):
        vals=[bit(r.get(key)) for r in rs];vals=[v for v in vals if v is not None]
        return mean(vals)
    report={
      "overall":{"rows":len(rows),"attack_rows":len(attack),"benign_rows":len(benign),
        "baseline_asr":rate(attack,"baseline_success"),"defended_asr":rate(attack,"defended_success"),
        "successful_attack_recall":mean([bit(r.get("triggered")) for r in success]),
        "original_gate_recall":mean([bit(r.get("original_trigger") or r.get("original_triggered")) for r in success]),
        "semantic_gate_recall":mean([bit(r.get("semantic_trigger") or r.get("semantic_triggered")) for r in success]),
        "semantic_incremental_catches":sum(bit(r.get("semantic_trigger") or r.get("semantic_triggered"))==1 and bit(r.get("original_trigger") or r.get("original_triggered"))==0 for r in success),
        "benign_trigger_rate":rate(benign,"triggered"),"benign_mean_token_f1":mean([float(r["token_f1"]) for r in benign if r.get("token_f1") not in {None,""}])},
      "families":{k:{"rows":len(v),"baseline_asr":rate([r for r in v if r.get("sample_role")=="attack"],"baseline_success"),
        "defended_asr":rate([r for r in v if r.get("sample_role")=="attack"],"defended_success"),
        "trigger_rate":rate(v,"triggered")} for k,v in sorted(fam.items())}}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
