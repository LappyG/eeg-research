"""Nested subject-level model selection and structured, recomputed permutations."""
import os,sys,time,json,resource
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,'src')
import numpy as np
from pathlib import Path
from validation import load_cache,nested_loso,subject_scores,permute_trials
from sklearn.metrics import balanced_accuracy_score
X,y,groups,runs,starts=load_cache('results/activations')
start=time.perf_counter();pred,selected,choices=nested_loso(X,y,groups)
subject=np.unique(groups);layer_scores=np.array([subject_scores(y,pred[:,i],groups) for i in range(12)]);selected_scores=subject_scores(y,selected,groups)
rng=np.random.default_rng(20261209);perms=int(sys.argv[1]) if len(sys.argv)>1 else 0
null=[];null_layers=[]
for p in range(perms):
 yp=permute_trials(y,groups,runs,rng); pp,ps,_=nested_loso(X,yp,groups)
 null.append(float(subject_scores(yp,ps,groups).mean()));null_layers.append([float(subject_scores(yp,pp[:,i],groups).mean()) for i in range(12)])
 np.savez_compressed('results/metrics/phase2/permutation_progress.npz', null_selected=np.array(null), null_layers=np.array(null_layers)); print('permutation',p+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
null=np.array(null);null_layers=np.array(null_layers)
rng_boot=np.random.default_rng(5);draw=rng_boot.integers(0,len(subject),(5000,len(subject)))
interval=np.percentile(layer_scores[:,draw].mean(axis=2),[2.5,97.5],axis=1).T
metrics={'n_subjects':int(len(subject)),'n_trials':int(len(y)),'selection':'3-fold GroupKFold of the 11 training subjects, choose layer and C maximizing mean inner-fold balanced accuracy','scores':'mean of held-out subject balanced accuracies','layer_mean':layer_scores.mean(1).tolist(),'layer_ci':interval.tolist(),'selected_mean':float(selected_scores.mean()),'selected_subject_scores':selected_scores.tolist(),'subjects':subject.tolist(),'choices':choices,'permutations':perms,'runtime_seconds':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'p_selected':float((1+(null>=selected_scores.mean()).sum())/(perms+1)) if perms else None}
if perms: metrics['layer_p_maxT']=[float((1+(null_layers.max(1)>=v).sum())/(perms+1)) for v in layer_scores.mean(1)]
Path('results/metrics/phase2').mkdir(exist_ok=True,parents=True)
Path('results/metrics/phase2/nested.json').write_text(json.dumps(metrics,indent=2))
np.savez_compressed('results/metrics/phase2/nested_raw.npz',labels=y,subjects=groups,runs=runs,starts=starts,predictions=pred,selected_predictions=selected,layer_subject_scores=layer_scores,null_selected=null,null_layers=null_layers)
print(json.dumps(metrics,indent=2),flush=True)
