import os,sys,time,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
from pathlib import Path
import numpy as np
from validation import load_cache,nested_loso,subject_scores
X,y,groups,runs,starts=load_cache('results/activations_temporal');out={};t=time.perf_counter()
for j,name in enumerate(['pre_cue_-2_to_0','cue_0_to_2','late_cue_2_to_4','post_cue_4_to_6']):
 _,pred,choices=nested_loso(X[:,j,:,:],y,groups);score=subject_scores(y,pred,groups)
 out[name]={'mean':float(score.mean()),'subject_scores':score.tolist(),'choices':choices,'trials':len(y)}
 Path('results/metrics/phase2/temporal.json').write_text(json.dumps(out,indent=2));print(name,out[name]['mean'],round(time.perf_counter()-t),flush=True)
out['elapsed_seconds']=time.perf_counter()-t
Path('results/metrics/phase2/temporal.json').write_text(json.dumps(out,indent=2))
