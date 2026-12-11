"""LOSO signal baselines from unscaled recordings; all fitted transforms are training-only."""
import os,sys,json,time,resource
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
from pathlib import Path
import numpy as np,mne
from scipy.signal import welch,butter,sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut,GroupKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score
from validation import logistic,subject_scores,validate_groups
mne.set_log_level('ERROR');items=[np.load(p) for p in sorted(Path('results/unscaled_eeg').glob('S*R*.npz'))];x=np.concatenate([a['x'] for a in items]);y=np.concatenate([a['labels'] for a in items]);g=np.concatenate([np.repeat(int(a['subject']),len(a['labels'])) for a in items]);out=Path('results/metrics/phase2/strict');out.mkdir(parents=True,exist_ok=True);t=time.perf_counter()
freq,p=welch(x,fs=200,nperseg=400,axis=-1);s=np.stack([np.log(np.maximum(p[:,:,(freq>=lo)&(freq<hi)].mean(-1),1e-20)) for lo,hi in [(4,8),(8,13),(13,30),(30,45)]],axis=-1).reshape(len(x),-1);band=sosfiltfilt(butter(4,[8,30],btype='bandpass',fs=200,output='sos'),x,axis=-1).astype(np.float32);result={}
for kind in ['majority','spectral','csp']:
 pred=np.zeros(len(y),dtype=int);choices=[]
 def build(h):
  if kind=='majority':return DummyClassifier(strategy='most_frequent')
  if kind=='spectral':return logistic(h)
  return make_pipeline(mne.decoding.CSP(n_components=h,reg=.1,log=True,norm_trace=False),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
 Z=band if kind=='csp' else s
 for tr,te in LeaveOneGroupOut().split(Z,y,g):
  validate_groups(tr,te,g);candidates=[0] if kind=='majority' else ([.01,1.] if kind=='spectral' else [4,8]);vals=[]
  for h in candidates:
   sc=[]
   for a,b in GroupKFold(3).split(Z[tr],y[tr],g[tr]):
    mod=build(h);mod.fit(Z[tr[a]],y[tr[a]]);sc.append(balanced_accuracy_score(y[tr[b]],mod.predict(Z[tr[b]])))
   vals.append(np.mean(sc))
  h=candidates[int(np.argmax(vals))];model=build(h);model.fit(Z[tr],y[tr]);pred[te]=model.predict(Z[te]);choices.append(h)
 scores=subject_scores(y,pred,g);result[kind]={'mean':float(scores.mean()),'subject_scores':scores.tolist(),'choices':choices};np.save(out/('pred_'+kind+'.npy'),pred);(out/'signal_baselines.json').write_text(json.dumps(result,indent=2));print(kind,round(time.perf_counter()-t,1),flush=True)
result['elapsed_seconds']=time.perf_counter()-t;result['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;(out/'signal_baselines.json').write_text(json.dumps(result,indent=2))
