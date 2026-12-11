"""Official filtering without scaler; cache bounded per-recording arrays for strict CV."""
import os,time,json,resource
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import mne,numpy as np
from universal_brain import load_processor
mne.set_log_level('ERROR');processor=load_processor('../universal-brain-base',device='eeg');processor.neuro.scaler=None
# The normalizer's clamp must follow train-only scaling, not raw filtering.
processor.neuro.clamp=None
out=Path('results/unscaled_eeg');out.mkdir(exist_ok=True,parents=True);start=time.perf_counter();names0=None
for file in sorted(Path('data/raw').glob('S*R*.edf')):
 dest=out/(file.stem+'.npz')
 if dest.exists():continue
 ref=np.load(Path('results/activations')/(file.stem+'.npz'))
 raw=mne.io.read_raw_edf(file,preload=True,verbose=False);mne.datasets.eegbci.standardize(raw);raw.set_montage('standard_1005',on_missing='raise',verbose=False)
 if names0 is None:names0=raw.ch_names
 if raw.ch_names!=names0:raise RuntimeError('Channel order mismatch across recordings')
 inp=processor(raw,starts=ref['starts'].tolist(),duration=4)
 np.savez_compressed(dest,x=inp['x'].numpy().astype('float32'),positions=inp['channel_positions'].numpy().astype('float32'),labels=ref['labels'],subject=ref['subject'],run=ref['run'],starts=ref['starts'],channels=np.array(raw.ch_names))
 print(file.name,flush=True)
print(json.dumps({'seconds':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
