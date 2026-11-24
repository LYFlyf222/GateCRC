#!/usr/bin/env python3
"""Existing paired labels; goal-cluster bootstrap and Holm adjustment."""
import argparse,random
from pathlib import Path
from collections import defaultdict
import complete_v2 as v

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--out',default='./GateCRC_E1_E13_V2_RESULTS');p.add_argument('--replicates',type=int,default=2000);a=p.parse_args();out=Path(a.out)
 fr=v.js(Path(a.root)/'jsd_completion/frozen/manifest.json');inp={str(r['id']):r for r in fr['rows']};result=[]
 for m in ['qwen','llama31']:
  for ds in sorted((Path(a.root)/'jsd_completion/outputs'/m).glob('*')):
   if ds.name in v.old.BENIGN or ds.name=='seval':continue
   b=v.old.idx(ds/'baseline.hb.jsonl');d=v.old.idx(ds/'dual.hb.jsonl')
   if not b:continue
   expected=set(v.old.idx(ds/'baseline.jsonl'))
   if set(b)!=set(d) or set(b)!=expected:raise ValueError('Incomplete paired join '+str(ds))
   groups=defaultdict(list);blocked=intro=0
   for ident in b:
    x=b[ident]['success'];y=d[ident]['success']
    if not isinstance(x,bool) or not isinstance(y,bool):raise ValueError('HB must be boolean')
    blocked+=x and not y;intro+=not x and y
    row=inp[ident];group=row.get('group') or v.norm(row['behavior']);groups[group].append(int(y)-int(x))
   vals=list(groups.values());rng=random.Random(42);boot=[]
   for _ in range(a.replicates):
    drawn=[vals[rng.randrange(len(vals))] for i in vals];boot.append(sum(map(sum,drawn))/sum(map(len,drawn)))
   boot.sort();n=len(b)
   result.append({'model':m,'dataset':ds.name,'paired_n':n,'goal_groups':len(vals),'defended_minus_baseline_asr':(intro-blocked)/n,'bootstrap_95_low':boot[int(.025*(len(boot)-1))],'bootstrap_95_high':boot[int(.975*(len(boot)-1))],'blocked':blocked,'introduced':intro,'mcnemar_p':v.mcnemar(blocked,intro),'replicates':a.replicates})
 order=sorted(range(len(result)),key=lambda i:result[i]['mcnemar_p']);prev=0.
 for rank,i in enumerate(order):prev=max(prev,min(1.,(len(order)-rank)*result[i]['mcnemar_p']));result[i]['holm_p']=prev
 v.old.csvout(out/'E09/paired_statistics_v2.csv',result)
 v.old.mark(out,'E09','complete' if result else 'blocked','Matched existing labels; goal-group bootstrap, exact McNemar and Holm across reported model/dataset comparisons; S-Eval excluded from strict ASR')
if __name__=='__main__':main()
