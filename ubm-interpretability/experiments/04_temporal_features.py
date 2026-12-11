"""Time windows relative to annotated target onset, not inferred movement phases."""
import os,time,json,resource
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1');os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import mne,numpy as np,torch,yaml
from universal_brain import load_encoder,load_processor
cfg=yaml.safe_load(Path('configs/pilot.yaml').read_text());mne.set_log_level('ERROR')
root=Path('results/activations_temporal');root.mkdir(parents=True,exist_ok=True)
dev='mps' if torch.backends.mps.is_available() else 'cpu'; start=time.perf_counter()
model=load_encoder(cfg['checkpoint'],device='eeg',progress=False).eval().to(dev);processor=load_processor(cfg['checkpoint'],device='eeg')
for file in sorted(Path('data/raw').glob('S*R*.edf')):
 target=root/(file.stem+'.npz')
 if target.exists():continue
 orig=np.load(Path('results/activations')/(file.stem+'.npz'))
 raw=mne.io.read_raw_edf(file,preload=True,verbose=False);mne.datasets.eegbci.standardize(raw);raw.set_montage('standard_1005',on_missing='raise',verbose=False)
 starts=orig['starts']; valid=(starts>=2)&(starts+6<=raw.times[-1]);starts=starts[valid]
 features=[]
 for offset in [-2,0,2,4]:
  inputs=processor(raw,starts=(starts+offset).tolist(),duration=2.0); windows=[]
  for i in range(len(starts)):
   layers={}
   def hook(k):
    def capture(module,args,res):
     t=res[0] if isinstance(res,tuple) else res
     layers[k]=t[:,:-4,:].mean(1).detach().cpu().numpy()[0]
    return capture
   hs=[v.register_forward_hook(hook(int(k))) for k,v in model.model.encoder.layers.items()]
   with torch.inference_mode():model(x=inputs['x'][i:i+1],channel_positions=inputs['channel_positions'][i:i+1])
   for h in hs:h.remove()
   windows.append(np.stack([layers[k] for k in range(12)]))
  features.append(np.stack(windows))
 np.savez_compressed(target,features=np.stack(features,axis=1),labels=orig['labels'][valid],subject=orig['subject'],run=orig['run'],starts=starts)
 print(file.name,len(starts),flush=True)
print(json.dumps({'seconds':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'device':dev}),flush=True)
