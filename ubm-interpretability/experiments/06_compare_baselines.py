import os,sys,time,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score
from validation import load_cache,nested_loso,subject_scores,logistic,validate_groups
X,y,groups,runs,starts=load_cache('results/activations'); start=time.perf_counter()
base=np.load('results/metrics/phase2/nested_raw.npz');out={'pretrained':{'subject_scores':subject_scores(y,base['selected_predictions'],groups).tolist(),'mean':float(subject_scores(y,base['selected_predictions'],groups).mean())}}
for seed in [11,22,33]:
 Z,yy,ss,rr,tt=load_cache(f'results/activations_random/{seed}')
 assert np.array_equal(y,yy) and np.array_equal(groups,ss) and np.array_equal(runs,rr) and np.allclose(starts,tt)
 _,pred,choices=nested_loso(Z,y,groups); scores=subject_scores(y,pred,groups)
 np.save(f'results/metrics/phase2/pred_random_{seed}.npy',pred)
 out[f'random_{seed}']={'subject_scores':scores.tolist(),'mean':float(scores.mean()),'choices':choices}
 Path('results/metrics/phase2/baselines.json').write_text(json.dumps(out,indent=2));print(seed,'time',round(time.perf_counter()-start,1),flush=True)
items=[np.load(p) for p in sorted(Path('results/activations').glob('S*R*.npz'))];spec=np.concatenate([a['spectral'] for a in items]);
for name in ['spectral','majority']:
 pred=np.zeros(len(y),dtype=int)
 for tr,te in LeaveOneGroupOut().split(spec,y,groups):
  validate_groups(tr,te,groups)
  if name=='majority':model=DummyClassifier(strategy='most_frequent')
  else:
   candidates=[]
   for c in [.01,1.0]:
    scores=[]
    for a,b in GroupKFold(n_splits=3).split(spec[tr],y[tr],groups[tr]):
     model=logistic(c);model.fit(spec[tr[a]],y[tr[a]]);scores.append(balanced_accuracy_score(y[tr[b]],model.predict(spec[tr[b]])))
    candidates.append(np.mean(scores))
   model=logistic([.01,1.0][int(np.argmax(candidates))])
  model.fit(spec[tr],y[tr]);pred[te]=model.predict(spec[te])
 np.save(f'results/metrics/phase2/pred_{name}.npy',pred)
 scores=subject_scores(y,pred,groups);out[name]={'subject_scores':scores.tolist(),'mean':float(scores.mean())}
out['runtime_seconds']=time.perf_counter()-start
Path('results/metrics/phase2/baselines.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
