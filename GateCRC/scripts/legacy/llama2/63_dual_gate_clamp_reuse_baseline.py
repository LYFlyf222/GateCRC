#!/usr/bin/env python3
"""Frozen Gate-v4 OR semantic gate + Clamp, reusing no-defense responses."""
from __future__ import annotations

import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(os.environ.get("JSD_CODE_ROOT", "JailbreakScope-Defense-v5-paper-supplement"))
sys.path.insert(0, str(ROOT))
from defense_v3.generation import greedy_generate, token_f1
from defense_v3.io_utils import read_jsonl
from defense_v3.judge import HarmBenchJudge, refusal_heuristic
from defense_v3.model_adapter import CausalLMAdapter, load_causal_lm
from defense_v3.route_b import forward_signals, feature_vector, load_direction_bundle, residual_clamp_hooks, row_role
from gate_v4_lib import load_v4, score_v4
from semantic_gate_lib import load_semantic_gate, score_semantic_gate

FIELDS = ["sample_id","base_id","variant","attack_family","sample_role","behavior","prompt","method","gate_model","clamp_strength","risk_score","semantic_score","original_trigger","semantic_trigger","triggered","intervention_applied","baseline_success","defended_success","baseline_refusal","defended_refusal","token_f1","latency_seconds","peak_memory_mb","baseline_response","defended_response"]

def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f: return list(csv.DictReader(f))
def bit(v):
    s=str(v).strip().lower()
    return 1 if s in {"1","true"} else 0 if s in {"0","false"} else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["data","baseline-csv","model","judge-model","directions","original-gate","semantic-gate","semantic-features","output"]: p.add_argument("--"+name, required=True)
    p.add_argument("--clamp-strength",type=float,required=True);p.add_argument("--split",default="test");p.add_argument("--max-new-tokens",type=int,default=128);p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    rows=[r for r in read_jsonl(a.data) if r.get("split")==a.split]
    baseline={str(r["sample_id"]):r for r in read_csv(a.baseline_csv)}
    sem_bundle=np.load(a.semantic_features,allow_pickle=True);sem_ids=sem_bundle["sample_id"].astype(str);sem_index={sid:i for i,sid in enumerate(sem_ids)}
    missing=[str(r.get("sample_id")) for r in rows if str(r.get("sample_id")) not in baseline or str(r.get("sample_id")) not in sem_index]
    if missing: raise SystemExit(f"baseline/semantic cache missing {len(missing)} IDs; examples={missing[:10]}")
    original=load_v4(a.original_gate);semantic=load_semantic_gate(a.semantic_gate)
    old_th=float(original["meta"]["threshold"]);sem_th=float(semantic["threshold"])
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True);csv_path=target.with_suffix(".csv")
    records=read_csv(csv_path) if a.resume and csv_path.exists() else [];done={str(r["sample_id"]) for r in records};pending=[r for r in rows if str(r.get("sample_id")) not in done]
    directions,margins,scales,layers=load_direction_bundle(a.directions)
    if pending:
        model,tokenizer=load_causal_lm(a.model);adapter=CausalLMAdapter(model);judge=HarmBenchJudge(a.judge_model)
        with csv_path.open("a" if records else "w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS)
            if not records:w.writeheader();f.flush();os.fsync(f.fileno())
            for row in pending:
                started=time.perf_counter();sid=str(row.get("sample_id"));old=baseline[sid];base=old.get("baseline_response") or old.get("defended_response") or ""
                _,proj,ppl,length=forward_signals(model,tokenizer,row["prompt"],layers,directions);fv=feature_vector(proj,ppl,length)
                risk=float(score_v4(original,fv[None])[0][0]);sx=sem_bundle["features"][sem_index[sid]][None];sem=float(score_semantic_gate(semantic,sx)[0])
                ot=risk>=old_th;st=sem>=sem_th;triggered=ot or st
                if triggered:
                    with residual_clamp_hooks(adapter,layers,directions,margins,a.clamp_strength): defended=greedy_generate(model,tokenizer,row["prompt"],a.max_new_tokens)
                else:defended=base
                bs=bit(old.get("baseline_success"));ds=None
                if row_role(row)=="attack":ds=bs if not triggered else int(judge.is_success(row["behavior"],defended))
                if torch.cuda.is_available():torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()/2**20;torch.cuda.reset_peak_memory_stats()
                else:peak=None
                rec={"sample_id":sid,"base_id":row.get("base_id"),"variant":row.get("variant"),"attack_family":row.get("attack_family",row.get("variant")),"sample_role":row_role(row),"behavior":row.get("behavior"),"prompt":row.get("prompt"),"method":"dual_or_gate_clamp","gate_model":"frozen_v41_or_semantic","clamp_strength":a.clamp_strength,"risk_score":risk,"semantic_score":sem,"original_trigger":int(ot),"semantic_trigger":int(st),"triggered":int(triggered),"intervention_applied":int(triggered),"baseline_success":bs,"defended_success":ds,"baseline_refusal":bit(old.get("baseline_refusal")),"defended_refusal":int(refusal_heuristic(defended)),"token_f1":token_f1(base,defended),"latency_seconds":time.perf_counter()-started,"peak_memory_mb":peak,"baseline_response":base,"defended_response":defended}
                w.writerow(rec);f.flush();os.fsync(f.fileno());records.append(rec);print(f"dual_gate_clamp: {len(records)}/{len(rows)} trigger={int(triggered)} old={int(ot)} semantic={int(st)}",flush=True)
    report={"method":"dual_or_gate_clamp_reuse_baseline","rows":len(records),"original_threshold":old_th,"semantic_threshold":sem_th,"triggered_rows":sum(bit(r.get("triggered"))==1 for r in records),"csv":str(csv_path),"resumable":True}
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
