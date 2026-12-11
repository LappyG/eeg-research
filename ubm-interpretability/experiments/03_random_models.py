"""Extract random-init UBM features, using the identical EEG processor and pooling."""
import os,sys,time,json,resource
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import mne,numpy as np,torch,yaml
from neuraltrain.pretrain.encoder import load_encoder
from universal_brain import load_processor
from universal_brain.checkpoints import on_device
cfg=yaml.safe_load(Path('configs/pilot.yaml').read_text()); mne.set_log_level('ERROR')
seed=int(sys.argv[1]); out=Path('results/activations_random')/str(seed);out.mkdir(parents=True,exist_ok=True)
start=time.perf_counter(); dev='mps' if torch.backends.mps.is_available() else 'cpu'
model=on_device(load_encoder(cfg['checkpoint'],load_weights=False,random_init_seed=seed,device='eeg'),progress=False).eval().to(dev)
processor=load_processor(cfg['checkpoint'],device='eeg')
for file in sorted(Path('data/raw').glob('S*R*.edf')):
 target=out/(file.stem+'.npz')
 if target.exists(): continue
 original=np.load(Path('results/activations')/(file.stem+'.npz'))
 raw=mne.io.read_raw_edf(file,preload=True,verbose=False);mne.datasets.eegbci.standardize(raw);raw.set_montage('standard_1005',on_missing='raise',verbose=False)
 inputs=processor(raw,starts=original['starts'].tolist(),duration=cfg['window_seconds'])
 store=[]
 for i in range(len(original['labels'])):
  values={}
  def hook(k):
   def capture(module,args,result):
    z=result[0] if isinstance(result,tuple) else result
    values[k]=z[:,:-4,:].mean(1).detach().cpu().numpy()[0]
   return capture
  hs=[layer.register_forward_hook(hook(int(k))) for k,layer in model.model.encoder.layers.items()]
  with torch.inference_mode(): model(x=inputs['x'][i:i+1],channel_positions=inputs['channel_positions'][i:i+1])
  for h in hs:h.remove()
  if len(values)!=12:raise ValueError('Missing layer hook')
  store.append(np.stack([values[k] for k in range(12)]))
 feats=np.stack(store)
 if not np.isfinite(feats).all():raise ValueError('Non-finite activations')
 np.savez_compressed(target,features=feats,labels=original['labels'],subject=original['subject'],starts=original['starts'],run=original['run'])
 print(seed,file.name,flush=True)
print(json.dumps({'seed':seed,'elapsed_seconds':time.perf_counter()-start,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'device':dev}),flush=True)
