"""Real EEG pilot: executed left vs right fist. Split subjects before fitting."""
import os,time,json,random,sys
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import mne,numpy as np,torch,yaml
cfg=yaml.safe_load(Path("configs/pilot.yaml").read_text())
from scipy.signal import welch
from universal_brain import load_encoder,load_processor
mne.set_log_level('ERROR'); torch.set_grad_enabled(False); torch.manual_seed(42)
cache=Path('results/activations');cache.mkdir(parents=True,exist_ok=True)
files=sorted(Path('data/raw').glob('S*R*.edf'))
if not files: raise RuntimeError('No complete EDF recordings found')
device='mps' if torch.backends.mps.is_available() else 'cpu'
encoder=load_encoder(cfg['checkpoint'],device='eeg',progress=False).eval().to(device)
processor=load_processor(cfg['checkpoint'],device='eeg')
for file in files:
 dest=cache/(file.stem+'.npz')
 if dest.exists(): continue
 started=time.perf_counter(); raw=mne.io.read_raw_edf(file,preload=True,verbose=False); mne.datasets.eegbci.standardize(raw)
 raw.set_montage('standard_1005',on_missing='raise',verbose=False)
 events,ids=mne.events_from_annotations(raw,verbose=False)
 events=events[np.isin(events[:,2],[ids['T1'],ids['T2']])]
 starts=events[:,0]/raw.info['sfreq']; labels=(events[:,2]==ids['T2']).astype(int)
 inputs=processor(raw,starts=starts.tolist(),duration=cfg['window_seconds'])
 x=inputs['x'].numpy(); freqs,psd=welch(x,fs=200,nperseg=400,axis=-1)
 spectral=np.stack([np.log(np.maximum(psd[:,:, (freqs>=lo)&(freqs<hi)].mean(-1),1e-16)) for lo,hi in [(4,8),(8,13),(13,30),(30,45)]],axis=-1).reshape(len(x),-1)
 data=[]
 for i in range(len(x)):
  layers={}
  def hook(k):
   def f(module,ins,out):
    t=out[0] if isinstance(out,tuple) else out
    layers[k]=t[:,:-4,:].mean(dim=1).detach().cpu().numpy()[0]
   return f
  handles=[layer.register_forward_hook(hook(int(k))) for k,layer in encoder.model.encoder.layers.items()]
  with torch.inference_mode(): encoder(x=inputs['x'][i:i+1],channel_positions=inputs['channel_positions'][i:i+1])
  for h in handles:h.remove()
  if len(layers)!=12: raise RuntimeError('Missing layer activation')
  data.append(np.stack([layers[k] for k in range(12)]))
 np.savez_compressed(dest,features=np.stack(data),spectral=spectral,labels=labels,subject=int(file.stem[1:4]),starts=starts,run=int(file.stem[-2:]))
 print(file.name,len(labels),'secs',round(time.perf_counter()-started,2),flush=True)
