import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import numpy as np,mne
from universal_brain import load_processor
mne.set_log_level('ERROR');p=load_processor('../universal-brain-base',device='eeg');p.neuro.scaler=None;p.neuro.clamp=None
root=Path('results/unscaled_temporal');root.mkdir(parents=True,exist_ok=True)
for f in sorted(Path('data/raw').glob('S*R*.edf')):
 target=root/(f.stem+'.npz')
 if target.exists():continue
 ref=np.load(Path('results/activations_temporal')/(f.stem+'.npz'));raw=mne.io.read_raw_edf(f,preload=True,verbose=False);mne.datasets.eegbci.standardize(raw);raw.set_montage('standard_1005',on_missing='raise',verbose=False)
 xs=[]
 for offset in [-2,0,2,4]:
  inp=p(raw,starts=(ref['starts']+offset).tolist(),duration=2);xs.append(inp['x'].numpy())
 np.savez_compressed(target,x=np.stack(xs,axis=1),positions=inp['channel_positions'].numpy(),labels=ref['labels'],subject=ref['subject'],run=ref['run'],starts=ref['starts'])
 print(f.name,flush=True)
