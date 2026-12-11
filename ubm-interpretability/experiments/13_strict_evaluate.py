import os,sys,json,time,resource
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
from pathlib import Path
import numpy as np
from validation import subject_scores,permute_trials
from strict_validation import strict_nested
meta=np.load('results/strict_features/trial_metadata.npz');y=meta['labels'];g=meta['subjects'];runs=meta['runs'];out=Path('results/metrics/phase2/strict');out.mkdir(parents=True,exist_ok=True)
seed=sys.argv[1] if len(sys.argv)>1 else 'pretrained';count=int(sys.argv[2]) if len(sys.argv)>2 else 0;jobs=int(os.getenv('UBM_CV_JOBS','3'));start=time.perf_counter()
individual,selected,choices=strict_nested(Path('results/strict_features')/seed,y,g,jobs=jobs)
layer_subject=np.array([subject_scores(y,individual[:,i],g) for i in range(12)]);scores=subject_scores(y,selected,g);rng=np.random.default_rng(20261209);nb=10000;rngb=np.random.default_rng(5);draw=rngb.integers(0,len(scores),(nb,len(scores)));ci=np.percentile(layer_subject[:,draw].mean(2),[2.5,97.5],axis=1).T
summary={'checkpoint':seed,'mean_selected':float(scores.mean()),'subject_scores':scores.tolist(),'selected_subject_bootstrap_95_ci':np.percentile(scores[draw].mean(axis=1),[2.5,97.5]).tolist(),'layer_mean':layer_subject.mean(1).tolist(),'layer_ci':ci.tolist(),'choices':choices,'seed':20261209,'permutations_requested':count}
np.savez_compressed(out/(seed+'_observed.npz'),labels=y,subjects=g,runs=runs,predictions=individual,selected_predictions=selected,layer_subject_scores=layer_subject)
(out/(seed+'_observed.json')).write_text(json.dumps(summary,indent=2))
progress=out/(seed+'_permutation_progress.npz')
if count and progress.exists():
 previous=np.load(progress);null=previous['null_selected'].tolist();null_layers=previous['null_layers'].tolist()
 if len(null)>count:raise ValueError('Existing permutation progress exceeds requested count')
 for _ in range(len(null)):permute_trials(y,g,runs,rng)
else:null=[];null_layers=[]
for p in range(len(null),count):
 yp=permute_trials(y,g,runs,rng);a,b,_=strict_nested(Path('results/strict_features')/seed,yp,g,jobs=jobs)
 null.append(float(subject_scores(yp,b,g).mean()));null_layers.append([float(subject_scores(yp,a[:,i],g).mean()) for i in range(12)])
 tmp=out/(seed+'_permutation_progress.tmp');
 with tmp.open('wb') as f: np.savez_compressed(f,null_selected=np.array(null),null_layers=np.array(null_layers))
 tmp.replace(progress)
 print('permutation',p+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
if count:
 null=np.array(null);null_layers=np.array(null_layers);summary.update({'p_selected':float((1+(null>=scores.mean()).sum())/(count+1)), 'p_layer_maxT':[float((1+(null_layers.max(1)>=v).sum())/(count+1)) for v in layer_subject.mean(1)]})
summary.update({'elapsed_seconds':time.perf_counter()-start,'main_process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
(out/(seed+'_result.json')).write_text(json.dumps(summary,indent=2))
