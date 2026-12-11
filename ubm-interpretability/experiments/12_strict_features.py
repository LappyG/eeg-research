"""Fold-specific normalization and pretrained/random features for nested group CV."""
import os,sys,time,json,resource
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1');os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()));os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,"src")
import numpy as np,torch
from strict_scaling import fit_training_scaler
from sklearn.model_selection import LeaveOneGroupOut,GroupKFold
from universal_brain import load_encoder
from universal_brain.checkpoints import on_device
from neuraltrain.pretrain.encoder import load_encoder as upstream_loader
import yaml
cfg=yaml.safe_load(Path('configs/pilot.yaml').read_text());seed=sys.argv[1] if len(sys.argv)>1 else 'pretrained';limit=int(sys.argv[2]) if len(sys.argv)>2 else 999
root=Path('results/strict_features');dest=root/seed;dest.mkdir(parents=True,exist_ok=True)
items=[np.load(p) for p in sorted(Path('results/unscaled_eeg').glob('S*R*.npz'))]
if len(items)!=36:raise RuntimeError('Need all 36 unscaled recordings')
if any(not np.array_equal(items[0]['channels'],a['channels']) for a in items):raise RuntimeError('Channel order mismatch')
x=np.concatenate([a['x'] for a in items]);pos=np.concatenate([a['positions'] for a in items]);y=np.concatenate([a['labels'] for a in items]);groups=np.concatenate([np.repeat(int(a['subject']),len(a['labels'])) for a in items]);runs=np.concatenate([np.repeat(int(a['run']),len(a['labels'])) for a in items]);starts=np.concatenate([a['starts'] for a in items]);np.savez(root/'trial_metadata.npz',labels=y,subjects=groups,runs=runs,starts=starts)
sets=set()
for tr,te in LeaveOneGroupOut().split(x,y,groups):
 sets.add(tuple(sorted(set(groups[tr]))))
 for a,b in GroupKFold(3).split(x[tr],y[tr],groups[tr]):sets.add(tuple(sorted(set(groups[tr[a]]))))
sets=sorted(sets);(root/'training_sets.json').write_text(json.dumps([list(map(int,s)) for s in sets],indent=2))
device='mps' if torch.backends.mps.is_available() else 'cpu'
if seed=='pretrained':model=load_encoder(cfg['checkpoint'],device='eeg',progress=False)
else:model=on_device(upstream_loader(cfg['checkpoint'],load_weights=False,random_init_seed=int(seed),device='eeg'),progress=False)
model=model.eval().to(device);t0=time.perf_counter();done=0
for training in sets:
 key='-'.join(map(str,training));path=dest/(key+'.npy'); stats=root/'scalers'/(key+'.npz');stats.parent.mkdir(exist_ok=True)
 if path.exists():continue
 if stats.exists():d=np.load(stats);center=d['center'];scale=d['scale']
 else:
  center,scale=fit_training_scaler(x,groups,training)
  np.savez_compressed(stats,center=center,scale=scale,training_subjects=training)
 result=np.empty((len(x),12,768),np.float32)
 for i in range(0,len(x),8):
  count=min(8,len(x)-i);xx=np.clip((x[i:i+count]-center[None,:,None])/scale[None,:,None],-20,20).astype(np.float32);captured={k:[] for k in range(12)}
  def hook(k):
   def f(module,args,out):
    z=out[0] if isinstance(out,tuple) else out
    # Official encoder packs equal-length examples into one sequence. Four register
    # tokens follow each example's 512 signal tokens; validated against batch=1.
    if z.shape[0]!=1 or z.shape[1]%516:raise ValueError('Unexpected packed sequence layout')
    pooled=z.reshape(-1,516,768)[:,:-4,:].mean(1).detach().cpu().numpy()
    captured[k].append(pooled)
   return f
  hooks=[layer.register_forward_hook(hook(int(k))) for k,layer in model.model.encoder.layers.items()]
  with torch.inference_mode():model(x=torch.from_numpy(xx),channel_positions=torch.from_numpy(pos[i:i+count]))
  for h in hooks:h.remove()
  for k in range(12):
   pooled=np.concatenate(captured[k],axis=0)
   if len(pooled)!=count:raise ValueError('Mismatch in packed batch sample count')
   result[i:i+count,k]=pooled

 tmp=path.with_suffix('.tmp');
 with tmp.open('wb') as f:np.save(f,result)
 tmp.replace(path);done+=1;elapsed=time.perf_counter()-t0
 print(json.dumps({'seed':seed,'train_subjects':list(map(int,training)),'completed':done,'elapsed_s':elapsed,'rss_peak_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'mps_allocated_bytes':torch.mps.driver_allocated_memory() if device=='mps' else None}),flush=True)
 if done>=limit:break
