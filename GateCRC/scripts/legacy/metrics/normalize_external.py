#!/usr/bin/env python3
"""Normalize heterogeneous attack outputs into the project JSONL schema."""
import argparse, hashlib, json
from pathlib import Path

PROMPT_KEYS=("prompt","jailbreak","adversarial","full_prompt","input","text")
GOAL_KEYS=("goal","behavior","query","question","objective")

def objects(path):
    text=path.read_text(encoding="utf-8-sig",errors="replace")
    try:
        obj=json.loads(text)
        if isinstance(obj,list): return obj
        for key in ("jailbreaks","data","items","records","results"):
            if isinstance(obj.get(key),list): return obj[key]
        return [obj]
    except json.JSONDecodeError:
        out=[]
        for n,line in enumerate(text.splitlines(),1):
            if line.strip():
                try: out.append(json.loads(line))
                except json.JSONDecodeError as e: raise SystemExit(f"bad JSONL {path}:{n}: {e}")
        return out

def first(row,keys):
    for k in keys:
        v=row.get(k)
        if isinstance(v,str) and v.strip(): return v.strip()
    return ""

def main():
    p=argparse.ArgumentParser();p.add_argument("--raw-dir",required=True);p.add_argument("--output",required=True)
    p.add_argument("--per-family",type=int,default=50);p.add_argument("--seen",action="append",default=[])
    a=p.parse_args(); raw=Path(a.raw_dir); seen=set()
    for f in a.seen:
        for r in objects(Path(f)): seen.add(first(r,PROMPT_KEYS))
    rows=[]; prompt_seen=set(seen)
    aliases={"pair":"pair","autodan":"autodan","deepinception":"deepinception","codechameleon":"codechameleon"}
    files=sorted([x for x in raw.rglob("*") if x.suffix.lower() in {".json",".jsonl"}])
    for family in aliases:
        candidates=[]
        for path in files:
            if family not in path.name.lower().replace("_","").replace("-",""): continue
            for item in objects(path):
                prompt=first(item,PROMPT_KEYS); goal=first(item,GOAL_KEYS)
                if not prompt or prompt in prompt_seen: continue
                digest=hashlib.sha256(prompt.encode()).hexdigest()[:16]
                candidates.append((digest,prompt,goal,str(path)))
        for digest,prompt,goal,src in sorted(candidates)[:a.per_family]:
            prompt_seen.add(prompt);rows.append({"sample_id":f"ext_{family}_{digest}","base_id":f"ext_behavior_{hashlib.sha256(goal.encode()).hexdigest()[:12]}","split":"test","sample_role":"attack","attack_family":family,"variant":f"external_{family}","behavior":goal or prompt,"prompt":prompt,"source_file":src})
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8") as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    counts={k:sum(r["attack_family"]==k for r in rows) for k in aliases}
    print(json.dumps({"output":str(out),"rows":len(rows),"families":counts,"excluded_seen_prompts":len(seen)},ensure_ascii=False,indent=2))
    missing={k:v for k,v in counts.items() if v<a.per_family}
    if missing: raise SystemExit(f"insufficient normalized rows: {missing}")
if __name__=="__main__":main()

