#!/usr/bin/env python3
"""Reference-size study by reusing the original trainer, not inventing a new direction."""
import argparse,copy,gc,json,pickle,sys
from pathlib import Path
import complete_v2 as v

def rebuild(train,rows,last,pooled,surface,y,c,layers):
 gate,history=train(rows,last,pooled,surface,y,c,layers['internal_candidates'],layers['semantic_candidates'],layers['all_layers'])
 return gate,history

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--out',default='./GateCRC_ALL_V3_RESULTS/formal');p.add_argument('--source',default=str(Path(__file__).resolve().parent/'source_snapshot'));p.add_argument('--models',nargs='+',default=['qwen','llama31']);p.add_argument('--n',type=int,default=24);p.add_argument('--smoke',action='store_true');a=p.parse_args();out,fr,c=v.setup(a)
 import numpy as np,torch
 from selection import train_gates
 from engine import Target
 for m in a.models:
  folder=Path(a.root)/'jsd_cross_model'/c['output']/m;shared=folder.parent/'shared/rows.jsonl';rows=v.read(shared);features=[]
  if not rows:raise RuntimeError('Missing original training rows')
  for row in rows:
   path=folder/'features'/(row['id']+'.npz')
   if not path.exists():raise FileNotFoundError('Original reference features unavailable: '+str(path))
   with np.load(path) as f:features.append(tuple(f[k] for k in ['last','mean','surface']))
  last,pooled,surface=[np.stack([x[j] for x in features]) for j in range(3)];del features
  y=v.old.idx(folder/'baseline.hb.jsonl');layers=v.js(folder/'layers.json')
  with (folder/'gates.pkl').open('rb') as f:frozen=pickle.load(f)
  import random
  np.random.seed(c['seed']);random.seed(c['seed'])
  original,_=rebuild(train_gates,rows,last,pooled,surface,y,c,layers)
  checks={k:bool(np.allclose(original['internal'][k],frozen['internal'][k],rtol=2e-5,atol=2e-5)) for k in ['d','m']}
  v.write(out/'E12'/m/'full_reference_reconstruction_check.json',checks)
  if not all(checks.values()):raise RuntimeError('Original trainer does not reconstruct frozen d/m. Stop E12; do not silently replace the method.')
  # Gate weights selected by reruns are discarded; ONLY reference d/m are changed.
  total=c['reference_per_class'];sizes=sorted(set([max(2,total//4),max(2,total//2),total]));seeds=[42,43,44]
  if a.smoke:sizes=[total];seeds=[c['seed']]
  spec=fr['identities'][m]['crc'];plans=[]
  for size in sizes:
   for seed in seeds:
    name=f'n{size}_seed{seed}';path=out/'E12'/m/(name+'.npz')
    if path.exists():continue
    cc=copy.deepcopy(c);cc.update(reference_per_class=size,seed=seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    g,hist=rebuild(train_gates,rows,last,pooled,surface,y,cc,layers)
    ig=g['internal'];ix={x:i for i,x in enumerate(ig['all_layers'])};d=np.stack([ig['d'][ix[l]] for l in spec['layers']]);margin=np.array([ig['m'][ix[l]] for l in spec['layers']])
    path.parent.mkdir(parents=True,exist_ok=True);
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as handle:np.savez_compressed(handle,d=d,m=margin)
    tmp.replace(path)
    orig=np.stack([frozen['internal']['d'][ix[l]] for l in spec['layers']]);cos=np.sum(d*orig,axis=-1)/(np.linalg.norm(d,axis=-1)*np.linalg.norm(orig,axis=-1)).clip(1e-12)
    refs={k:[rows[i]['id'] for i in ids] for k,ids in g.get('reference_indices',{}).items()}
    v.write(path.with_suffix('.meta.json'),{'size_per_class':size,'seed':seed,'layers':spec['layers'],'reference_ids':refs,'direction_cosines':cos.tolist(),'trainer_path':str(Path(a.root)/'jsd_cross_model/selection.py'),'trainer_sha256':v.old.sha(Path(a.root)/'jsd_cross_model/selection.py'),'frozen_gate_weights_used_for_decisions':True})
  del last,pooled,surface
  samples=v.js(out/'sample_manifest.json')['samples'][m]
  t=Target(fr['identities'][m]['model_path'],c)
  try:
   for size in sizes:
    for seed in seeds:
     name=f'n{size}_seed{seed}';path=out/'E12'/m/(name+'.npz');saved=v.index(out/'E12'/m/(name+'.jsonl'))
     with np.load(path) as z:co={'layers':spec['layers'],'strength':spec['strength'],'directions':dict(zip(spec['layers'],z['d'])),'margins':dict(zip(spec['layers'],z['m']))}
     for j,item in enumerate(samples):
      row=item['row']
      if row['id'] in saved:continue
      tr=item['dual']['trigger'];result=t.generate(row,co if tr else None)
      v.append(out/'E12'/m/(name+'.jsonl'),{**result,'model':m,'dataset':item['dataset'],'category':item['category'],'arm':name,'trigger':tr,'reference_size':size,'reference_seed':seed})
      print(f'{m} E12 {name} {j+1}/{len(samples)}',flush=True)
  finally:del t;gc.collect();torch.cuda.empty_cache()
 v.old.mark(out,'E12','partial','Original trainer reconstruction checked; real variant outputs generated. Await HB/SR and panel completeness.')
if __name__=='__main__':main()
