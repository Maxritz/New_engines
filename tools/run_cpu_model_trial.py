#!/usr/bin/env python3
"""Measure a locally staged model; never deletes it or fetches data.

Usage: run_cpu_model_trial.py MODEL LABEL [--rounds N]
Capture unsupported models as failures, not as benchmark results.
"""
import argparse, hashlib, json, os, platform, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('label');p.add_argument('--rounds',type=int,default=4);a=p.parse_args()
if not a.label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in a.label):p.error('invalid label')
if a.rounds<2 or a.rounds>200:p.error('rounds must be 2..200')
out=Path('docs/evidence/run86')/a.label;out.mkdir(parents=True,exist_ok=False)
def hashfile(alg):
 h=hashlib.new(alg)
 with a.model.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
manifest={'file':a.model.name,'bytes':a.model.stat().st_size,'sha256':hashfile('sha256'),'md5':hashfile('md5'),'platform':platform.platform(),'affinity':sorted(os.sched_getaffinity(0)),'reference_commit':'b8d32bd4fb5af838843a6616776b9a44dc3ac0b3','reference_native':False,'reference_openmp':False,'rounds':a.rounds,'warmup':2,'page_cache':'uncontrolled','runs':[]}
def run(tag,cmd):
 t=time.monotonic();r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=900);(out/(tag+'.stdout')).write_text(r.stdout);(out/(tag+'.stderr')).write_text(r.stderr);manifest['runs'].append({'tag':tag,'argv':cmd,'exit_code':r.returncode,'seconds':round(time.monotonic()-t,3)});return r.returncode
try:
 run('inspect',['build/run86/gguf_inspect',str(a.model)])
 base=['build/run86/llama_compare',str(a.model),'--no-flash','--strict-context','--threads','2','--rounds',str(a.rounds),'--prefill','128','--decode','32','--context','256','--max-weight-mib','2048']
 for tag,flag in [('A1',[]),('B1',['--auto-ffn']),('B2',['--auto-ffn']),('A2',[])]:
  if run(tag,base+flag)!=0:break
 if len(manifest['runs'])==5 and manifest['runs'][-1]['exit_code']==0:run('auto-correct',['build/run86/auto_prefill_model_test',str(a.model)])
finally:
 manifest['sha256_after']=hashfile('sha256');(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
if manifest['sha256']!=manifest['sha256_after'] or any(r['exit_code'] for r in manifest['runs']):
 raise SystemExit(1)
