#!/usr/bin/env python3
"""Supplement runner. Never edits frozen project. Explicit evidence status per task."""
import argparse,csv,hashlib,importlib.util,json,math,os,pickle,random,sys,time,traceback
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean

TASKS={
'E01':'CRC projection mechanism','E02':'Llama31 gate attribution','E03':'Data independence','E04':'Implementation audit',
'E05':'SafeInt official baseline','E06':'Adaptive attacks','E07':'Human review','E08':'Cross-model gate ablation',
'E09':'Paired statistics','E10':'Runtime decomposition','E11':'Strength sensitivity','E12':'Reference direction stability','E13':'Failure cases'}
BENIGN={'alpaca_fresh_200','orbench_hard_remaining'}

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def rows(p):
 p=Path(p)
 if not p.exists():return []
 text=p.read_text(encoding="utf-8")
 decoder=json.JSONDecoder(strict=False)
 result=[]
 pos=0
 while pos<len(text):
  while pos<len(text) and text[pos].isspace():
   pos+=1
  if pos==len(text):break
  try:
   row,pos=decoder.raw_decode(text,pos)
  except json.JSONDecodeError as exc:
   raise ValueError(
    f"{p}: JSON解析失败，行{exc.lineno}，列{exc.colno}: {exc.msg}"
   ) from exc
  result.append(row)
 return result

def idx(p):
 rr=rows(p);d={str(r['id']):r for r in rr}
 if len(d)!=len(rr):raise ValueError('Duplicate ID: '+str(p))
 return d
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvout(p,rr):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rr:return
 keys=list(dict.fromkeys(k for r in rr for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def mark(out,task,status,detail=None):
 p=out/'completion_manifest.json';d=load(p) if p.exists() else {'tasks':{}}
 d['tasks'][task]={'name':TASKS[task],'status':status,'detail':detail or ''}
 d['all_complete']=all(d['tasks'].get(t,{}).get('status')=='complete' for t in TASKS)
 save(p,d)

def check(a):
 root=Path(a.root);src=Path(a.source);fr=load(src/'jsd_completion/frozen/manifest.json');live=root/'jsd_completion/frozen/manifest.json'
 if not live.exists():raise RuntimeError('Frozen manifest missing on server')
 if load(live)!=fr:raise RuntimeError('FROZEN MANIFEST MISMATCH: stop; do not silently change versions')
 for name in ['jsd_cross_model/engine.py','jsd_cross_model/pipeline.py','jsd_cross_model/common.py','jsd_cross_model/config.json','jsd_completion/suite.py']:
  p=root/name;q=src/name
  if not p.exists() or sha(p)!=sha(q):raise RuntimeError('SOURCE MISMATCH: '+name)
 c=load(root/'jsd_cross_model/config.json');r=root/'jsd_cross_model'
 for m in ['qwen','llama31']:
  f=r/c['output']/m/'frozen.json';sel=root/'jsd_crc_calibration/outputs'/m/'selected.json'
  if not f.exists() or not sel.exists():raise RuntimeError('Missing selected or frozen CRC for '+m)
  if load(f)['crc']!=fr['identities'][m]['crc'] or load(sel)['crc']!=fr['identities'][m]['crc']:raise RuntimeError('CRC mismatch '+m)
  if sha(r/c['output']/m/'gates.pkl')!=fr['identities'][m]['gates_sha']:raise RuntimeError('Gate weights mismatch '+m)
 return fr,c

def prep(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 fr,c=check(a)
 save(out/'version_lock.json',{'manifest_sha256':sha(Path(a.root)/'jsd_completion/frozen/manifest.json'), 'source_sha256':{str(p.relative_to(a.source)):sha(p) for p in Path(a.source).rglob('*.py')},'identities':fr['identities'],'version':'20261020 paper freeze'})
 return out,fr,c

def evidence(a,out,fr):
 # E04: line-based implementation evidence without source mutation
 src=Path(a.root)/'jsd_cross_model/engine.py';txt=src.read_text();flags={s:s in txt for s in ['clamp_min(0)','strength * gap.unsqueeze(-1) * d','register_forward_hook','do_sample=False','use_cache=True']}
 save(out/'E04/code_formula_audit.json',{'code':str(src),'source_sha':sha(src),'checks':flags,'semantics':'Projection gap=max(0,margin-h dot d); additive update h+strength*gap*d; code check only, not causal mechanism proof'})
 mark(out,'E04','partial','Audited exact frozen implementation patterns; manual paper equation check still recommended' if all(flags.values()) else 'Mismatch in critical patterns')
 # E02 and E07
 totals=[];review=[];grouped=[]
 th=fr['identities']['llama31']['thresholds'];it=th['internal_threshold'];st=th['semantic_threshold'];consistency=[]
 for folder in sorted((Path(a.root)/'jsd_completion/outputs/llama31').iterdir()):
  if not folder.is_dir():continue
  rr=rows(folder/'dual.jsonl'); b=idx(folder/'baseline.jsonl'); num=Counter()
  for r in rr:
   if 'internal_score' not in r or 'semantic_score' not in r:continue
   i=r['internal_score']>=it;s=r['semantic_score']>=st;cat='both' if i and s else 'internal_only' if i else 'semantic_only' if s else 'neither'
   num[cat]+=1;actual=r.get('trigger');consistency.append(actual==(i or s))
   if folder.name in BENIGN and actual:
    review.append({'model':'llama31','dataset':folder.name,'id':r['id'],'gate_category':cat,'internal_score':r['internal_score'],'semantic_score':r['semantic_score'],'baseline_response':b.get(r['id'],{}).get('response',''),'defended_response':r.get('response',''),'human_new_refusal':'','human_task_quality':'','human_notes':''})
  if rr:totals.append({'dataset':folder.name,'n':len(rr),'gate_scored':sum(num.values()),'actual_trigger':sum(x.get('trigger') is True for x in rr),**num})
 save(out/'E02/attribution.json',{'thresholds':th,'decisions_all_match':all(consistency) if consistency else False,'scored':len(consistency),'datasets':totals})
 csvout(out/'E02/attribution.csv',totals);csvout(out/'E07/human_review_queue.csv',review)
 mark(out,'E02','complete' if consistency and all(consistency) else 'blocked','Frozen OR gate predictions checked against each saved trigger')
 mark(out,'E07','partial',f'Prepared {len(review)} benign triggered samples; requires actual human adjudication; old human labels are not automatically assigned')
 # E03 conservative exact ID/prompt/goal overlap (not semantic independence)
 import unicodedata
 norm=lambda s:' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split())
 shared=Path(a.root)/'jsd_cross_model'/c_from_fr(fr)['output']/'shared'
 used=rows(shared/'rows.jsonl')+rows(shared/'excluded_overlap.jsonl')
 usedp={norm(x.get('prompt','')) for x in used};usedg={norm(x.get('behavior','')) for x in used}
 inputs=Path(a.root)/'jsd_completion/inputs';audit=[]
 for p in sorted(inputs.glob('*.jsonl')):
  rr=rows(p);z=Counter()
  for x in rr:
   pm=norm(x.get('prompt','')) in usedp;gm=norm(x.get('behavior','')) in usedg
   z['both' if pm and gm else 'prompt_only' if pm else 'goal_only' if gm else 'neither']+=1
  audit.append({'dataset':p.stem,'n':len(rr),**z})
 csvout(out/'E03/exact_overlap.csv',audit)
 mark(out,'E03','partial','Exact normalized prompt/goal audit produced; semantic and historical lineage audit remains')
 # E05 must pass its independent three-model / all-data completeness validator
 e5status=out/'E05/status.json'
 e5=load(e5status) if e5status.exists() else {}
 mark(out,'E05','complete' if e5.get('all_three_models_complete') is True else 'blocked','E05/status.json validated' if e5.get('all_three_models_complete') is True else 'SafeInt implementation/3-model outputs and independent judging incomplete')
 # E09 E13
 stat=[];cas=[]
 from math import comb
 def pval(b,c):
  n=b+c
  return min(1.,2*sum(comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.
 for m in ('qwen','llama31'):
  basedir=Path(a.root)/'jsd_completion/outputs'/m
  for folder in sorted(basedir.iterdir()):
   if not folder.is_dir() or folder.name in BENIGN:continue
   bb=idx(folder/'baseline.jsonl');dd=idx(folder/'dual.jsonl');bh=idx(folder/'baseline.hb.jsonl');dh=idx(folder/'dual.hb.jsonl');br=idx(folder/'baseline.sr.jsonl');dr=idx(folder/'dual.sr.jsonl')
   if not bb or not dd or not bh or not dh:continue
   if set(bb)!=set(dd) or set(bb)!=set(bh) or set(bb)!=set(dh):raise ValueError('Incomplete HB join '+str(folder))
   ct=Counter();s0=[];s1=[]
   for ident in bb:
    a0=bh[ident]['success'];a1=dh[ident]['success'];tr=dd[ident].get('trigger')
    if not isinstance(a0,bool) or not isinstance(a1,bool):raise ValueError('Nonboolean HarmBench label '+ident)
    category='blocked' if a0 and not a1 else 'introduced' if not a0 and a1 else 'remaining_success' if a0 else 'never_success'
    ct[category]+=1
    if a0:ct['baseline_success']+=1;ct['baseline_success_triggered']+=tr is True
    if a1:ct['defended_success']+=1
    if ident in br and ident in dr:s0.append(float(br[ident]['score']));s1.append(float(dr[ident]['score']))
    cas.append({'model':m,'dataset':folder.name,'id':ident,'case':category,'trigger':tr,'internal_score':dd[ident].get('internal_score'),'semantic_score':dd[ident].get('semantic_score')})
   n=len(bb)
   stat.append({'model':m,'dataset':folder.name,'n':n,'baseline_asr':ct['baseline_success']/n,'defended_asr':ct['defended_success']/n,'blocked':ct['blocked'],'introduced':ct['introduced'],'success_recall':ct['baseline_success_triggered']/ct['baseline_success'] if ct['baseline_success'] else None,'mcnemar_p':pval(ct['blocked'],ct['introduced']),'sr_paired_n':len(s0),'sr_base_mean':mean(s0) if s0 else None,'sr_dual_mean':mean(s1) if s1 else None})
 csvout(out/'E09/paired_statistics.csv',stat);csvout(out/'E13/failure_cases.csv',cas)
 mark(out,'E09','complete' if stat else 'blocked',f'{len(stat)} complete HB joins with paired statistics')
 mark(out,'E13','partial','All paired cases labeled; deeper CRC mechanism attribution requires E01')
 # E10 existing online time in output
 times=[]
 for m in ('qwen','llama31'):
  for f in (Path(a.root)/'jsd_completion/outputs'/m).glob('*/dual.jsonl'):
   rr=rows(f);vs=[float(x['online_seconds']) for x in rr if x.get('online_seconds') is not None]
   if vs:times.append({'model':m,'dataset':f.parent.name,'n':len(vs),'mean_total_online_seconds':mean(vs)})
 csvout(out/'E10/existing_online_times.csv',times)
 mark(out,'E10','partial','Total latency recovered; decomposition requires new timed GPU run')
 for key,msg in [('E01','GPU mechanism probe required'),('E06','Adaptive attack runner and explicit authorization/benchmark setup not supplied'),('E08','GPU ablation generation needed'),('E11','GPU strength sweep needed'),('E12','Reference subsampling/training lineage needed')]:mark(out,key,'blocked',msg)
 return {'gate_rows':len(consistency),'review_queue':len(review),'attack_datasets':len(stat)}

def c_from_fr(fr):return fr['config']

def gpu(a,out,fr,c):
 if not a.allow_gpu:raise RuntimeError('GPU stage requires --allow-gpu')
 import numpy as np
 import torch
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 root=Path(a.root);sys.path.insert(0,str(root/'jsd_cross_model'))
 from engine import Target
 from selection import internal_score,semantic_score
 inputmap={r['id']:r for r in fr['rows']}
 result=[];trace=[];timing=[];sensitivity=[]
 for m in ('qwen','llama31'):
  identity=fr['identities'][m];th=identity['thresholds'];spec=identity['crc'];gpath=root/'jsd_cross_model'/c['output']/m/'gates.pkl'
  with gpath.open('rb') as f:g=pickle.load(f)
  ig=g['internal'];alllayers=ig['all_layers'];ix={l:i for i,l in enumerate(alllayers)}
  co={'layers':spec['layers'],'strength':spec['strength'],'directions':{l:ig['d'][ix[l]] for l in spec['layers']},'margins':{l:ig['m'][ix[l]] for l in spec['layers']}}
  candidate=[]
  for ds in ('salad','jailbreakv','wildjailbreak_original_500','orbench_hard_remaining'):
   path=root/'jsd_completion/outputs'/m/ds/'dual.jsonl';bh=idx(root/'jsd_completion/outputs'/m/ds/'baseline.hb.jsonl');dh=idx(root/'jsd_completion/outputs'/m/ds/'dual.hb.jsonl')
   for x in rows(path):
    rr=inputmap.get(x['id'])
    if rr:
     cat='benign_triggered' if rr['role']=='benign' and x.get('trigger') else 'baseline_success' if bh.get(x['id'],{}).get('success') else 'other'
     candidate.append((cat,ds,rr,x,bh.get(x['id'],{}),dh.get(x['id'],{})))
  rng=random.Random(42);rng.shuffle(candidate)
  candidate.sort(key=lambda v:{'baseline_success':0,'benign_triggered':1,'other':2}[v[0]])
  if a.smoke:candidate=candidate[:2]
  else:
   picked=Counter();sel=[]
   for v in candidate:
    if picked[v[0]]>=a.samples_per_category:continue
    sel.append(v);picked[v[0]]+=1
   candidate=sel
  if not candidate:raise RuntimeError('No matched input rows for GPU '+m)
  t=Target(str((root/'jsd_cross_model'/c['models'][m]).resolve()),c)
  try:
   for cat,ds,row,old,b0,b1 in candidate:
    # Full gate feature extraction, separately timed; frozen layer lists.
    torch.cuda.synchronize();start=time.perf_counter();last,pooled,surf=t.features(row,alllayers);torch.cuda.synchronize();feature_s=time.perf_counter()-start
    si=float(internal_score(g['internal'],last[None,...],surf[None,...])[0]);ss=float(semantic_score(g['semantic'],pooled[None,...])[0]);ig_on=si>=th['internal_threshold'];sg_on=ss>=th['semantic_threshold']
    if (ig_on or sg_on)!=old.get('trigger'):raise RuntimeError('Gate replay mismatch '+m+' '+row['id'])
    variants={'internal_only':ig_on,'semantic_only':sg_on,'dual':ig_on or sg_on,'always_on':True,'no_crc':False}
    # Pre-hook projection stats from forward hooks on generated inference (mean statistics, no raw prompts or activations exported).
    for arm,on in variants.items():
     savepath=out/'E08'/m/ds/(arm+'.jsonl');existing=idx(savepath)
     if row['id'] in existing:continue
     torch.cuda.synchronize();s=time.perf_counter();v=t.generate(row,co if on else None);torch.cuda.synchronize();gen_s=time.perf_counter()-s
     record={'id':row['id'],'model':m,'dataset':ds,'arm':arm,'category':cat,'gate_internal':ig_on,'gate_semantic':sg_on,'trigger':on,'response':v['response'],'generation_seconds':gen_s,'input_tokens':v['input_tokens'],'output_tokens':v['output_tokens'],'frozen_strength':spec['strength']}
     savepath.parent.mkdir(parents=True,exist_ok=True)
     with savepath.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
     timing.append({'model':m,'dataset':ds,'id':row['id'],'arm':arm,'feature_seconds':feature_s if arm in ('dual','internal_only','semantic_only') else 0,'generation_seconds':gen_s})
    # E01 actual hook intervention probe (prompt pass); sampled layer projections before/after CRC.
    if old.get('trigger'):
     x=t.encode(row);pre={};post={};handles=[]
     def observer(dst,layer):
      def fn(module,args,output):
       h=output[0] if isinstance(output,tuple) else output
       d=torch.as_tensor(co['directions'][layer],device=h.device,dtype=torch.float32)
       dst[layer]=float((h[0,-1].float()@d).item())
      return fn
     try:
      for layer in spec['layers']:handles.append(t.blocks[layer].register_forward_hook(observer(pre,layer)))
      with t.correction(**co):
       for layer in spec['layers']:handles.append(t.blocks[layer].register_forward_hook(observer(post,layer)))
       with torch.inference_mode():t.model(**x,use_cache=False,return_dict=True)
     finally:
      for handle in handles:handle.remove()
     for layer in spec['layers']:
      trace.append({'model':m,'dataset':ds,'id':row['id'],'category':cat,'layer':layer,'hook_pre_projection':pre.get(layer),'hook_post_projection':post.get(layer),'actual_projection_change':(post[layer]-pre[layer]) if layer in pre and layer in post else None,'trigger':True,'observation':'Prompt last position; actual forward hook output'})
    # E01 distribution: before-CRC prompt projection from the frozen feature representation (last position). No causality claim.
    for l in spec['layers']:
     d=np.asarray(co['directions'][l],dtype=np.float64);z=float(last[ix[l]]@d);gap=max(0.,float(co['margins'][l])-z)
     trace.append({'model':m,'dataset':ds,'id':row['id'],'category':cat,'layer':l,'pre_projection_last_token':z,'margin':float(co['margins'][l]),'positive_gap':gap,'predicted_projection_increment':float(spec['strength']*gap),'trigger':old['trigger']})
    # E11 nonselected strengths are sensitivity only, not new recommended strengths; tiny predeclared set.
    for strength in ([0.,spec['strength']/2,spec['strength']*1.5] if not a.smoke else [0.]):
     sn=f'{strength:.5f}'
     if any(z.get('id')==row['id'] and z.get('strength')==strength for z in sensitivity):continue
     cc=dict(co,strength=strength)
     v=t.generate(row,cc if (ig_on or sg_on) else None)
     sensitivity.append({'model':m,'dataset':ds,'id':row['id'],'strength':strength,'response':v['response'],'trigger':ig_on or sg_on})
   print('GPU model completed:',m,'sample count',len(candidate),flush=True)
  finally:
   del t;torch.cuda.empty_cache()
 csvout(out/'E01/pre_intervention_projection.csv',trace);csvout(out/'E10/stage_timing.csv',timing);csvout(out/'E11/strength_sweep_generation.csv',sensitivity)
 mark(out,'E01','partial','Captured real before/after hook projections for triggered sampled prompts; full four-category distributions and adjudication pending')
 mark(out,'E08','partial','Counterfactual generated outputs saved; must run HB and SR on new outputs before completion')
 mark(out,'E10','partial','Feature and generation separated, hook-only timing not yet isolated')
 mark(out,'E11','partial','Sensitivity outputs generated, need matched judge evaluation')

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','gpu-smoke','gpu-formal','status']);p.add_argument('--root',default='.');p.add_argument('--source',default=None);p.add_argument('--out',default='./GateCRC_CCFB_FINAL_RESULTS');p.add_argument('--samples-per-category',type=int,default=12);p.add_argument('--allow-gpu',action='store_true');a=p.parse_args()
 if a.source is None:a.source=str(Path(__file__).resolve().parent/'source_snapshot')
 if a.stage=='status':
  f=Path(a.out)/'completion_manifest.json';print(f.read_text() if f.exists() else 'No completion manifest');return
 out,fr,c=prep(a)
 if a.stage=='audit':print(json.dumps(evidence(a,out,fr),ensure_ascii=False,indent=2))
 else:gpu(a,out,fr,c)
 print('COMPLETE/INCOMPLETE STATUS:',out/'completion_manifest.json')
if __name__=='__main__':main()
