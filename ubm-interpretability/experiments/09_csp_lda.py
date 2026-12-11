"""Within-subject LOSO CSP-LDA; preprocessing is applied per recording, CSP fit only on train."""
import os,sys,time,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path('.mpl').resolve());sys.path.insert(0,'src')
from pathlib import Path
import mne,numpy as np
from scipy.signal import butter,sosfiltfilt
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from universal_brain import load_processor
from validation import load_cache,subject_scores,validate_groups
mne.set_log_level('ERROR');t=time.perf_counter();_,y,groups,runs,starts=load_cache('results/activations');cache=Path('results/activations/csp_epochs.npy')
if cache.exists():X=np.load(cache)
else:
 processor=load_processor('../universal-brain-base',device='eeg');blocks=[]
 for f in sorted(Path('data/raw').glob('S*R*.edf')):
  a=np.load(Path('results/activations')/(f.stem+'.npz'));raw=mne.io.read_raw_edf(f,preload=True,verbose=False);mne.datasets.eegbci.standardize(raw);raw.set_montage('standard_1005',on_missing='raise',verbose=False)
  x=processor(raw,starts=a['starts'].tolist(),duration=4)['x'].numpy();sos=butter(4,[8,30],btype='bandpass',fs=200,output='sos');blocks.append(sosfiltfilt(sos,x,axis=-1).astype('float32'))
 X=np.concatenate(blocks);np.save(cache,X)
print('epochs',X.shape,'seconds',round(time.perf_counter()-t),flush=True)
pred=np.zeros(len(y),dtype=int);chosen=[]
for tr,te in LeaveOneGroupOut().split(X,y,groups):
 validate_groups(tr,te,groups);scores=[]
 for n in [4,8]:
  vals=[]
  for a,b in GroupKFold(n_splits=3).split(X[tr],y[tr],groups[tr]):
   model=make_pipeline(mne.decoding.CSP(n_components=n,reg=0.1,log=True,norm_trace=False),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
   model.fit(X[tr[a]],y[tr[a]]);vals.append(balanced_accuracy_score(y[tr[b]],model.predict(X[tr[b]])))
  scores.append(np.mean(vals))
 n=[4,8][int(np.argmax(scores))];model=make_pipeline(mne.decoding.CSP(n_components=n,reg=0.1,log=True,norm_trace=False),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'));model.fit(X[tr],y[tr]);pred[te]=model.predict(X[te]);chosen.append(n)
 print('subject',int(groups[te][0]),'seconds',round(time.perf_counter()-t),flush=True)
np.save('results/metrics/phase2/pred_csp.npy',pred)
scores=subject_scores(y,pred,groups);out={'mean':float(scores.mean()),'subject_scores':scores.tolist(),'components_by_subject':chosen,'elapsed_seconds':time.perf_counter()-t}
Path('results/metrics/phase2/csp_lda.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
