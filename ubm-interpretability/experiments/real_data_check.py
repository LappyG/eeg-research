import os,time,json
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import mne,torch
from universal_brain import load_encoder,load_processor
raw=mne.io.read_raw_edf('data/raw/S001R03.edf',preload=True,verbose=False)
mne.datasets.eegbci.standardize(raw)
raw.set_montage('standard_1005',on_missing='raise',verbose=False)
events,event_id=mne.events_from_annotations(raw,verbose=False)
print('events',event_id, 'n',len(events),'sample_rate',raw.info['sfreq'],flush=True)
starts=[float(events[0,0]/raw.info['sfreq'])]
processor=load_processor('../universal-brain-base',device='eeg')
start=time.perf_counter(); inputs=processor(raw,starts=starts,duration=4.0)
print('preprocess seconds',time.perf_counter()-start,{k:tuple(v.shape) for k,v in inputs.items()},flush=True)
m=load_encoder('../universal-brain-base',device='eeg',progress=False).eval().to('mps' if torch.backends.mps.is_available() else 'cpu')
with torch.inference_mode():
 start=time.perf_counter(); y=m(**inputs)
 if torch.backends.mps.is_available():torch.mps.synchronize()
 print('infer seconds',time.perf_counter()-start,'shape',tuple(y.shape),'finite',bool(torch.isfinite(y).all()),flush=True)
