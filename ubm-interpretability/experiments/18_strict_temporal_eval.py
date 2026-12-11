import os,sys,time,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
from pathlib import Path
import numpy as np
from strict_validation import strict_nested
from validation import subject_scores
m=np.load('results/strict_temporal/trial_metadata.npz');y=m['labels'];g=m['subjects'];out={};t=time.perf_counter();r=Path('results/metrics/phase2/strict');r.mkdir(exist_ok=True,parents=True)
for i,name in enumerate(['pre_cue_-2_to_0','cue_0_to_2','late_cue_2_to_4','post_cue_4_to_6']):
 _,pred,choices=strict_nested(Path('results/strict_temporal')/str(i),y,g,jobs=3);scores=subject_scores(y,pred,g);out[name]={'mean':float(scores.mean()),'subject_scores':scores.tolist(),'choices':choices};np.save(r/('pred_temporal_'+str(i)+'.npy'),pred);(r/'temporal.json').write_text(json.dumps(out,indent=2));print(name,out[name]['mean'],time.perf_counter()-t,flush=True)
