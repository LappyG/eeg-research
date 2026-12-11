"""Cue-relative features using the training-only scaler of each nested fold."""
import os,json,time,resource
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1');os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()));os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch
from universal_brain import load_encoder
root=Path('results/strict_temporal');root.mkdir(exist_ok=True,parents=True)
items=[np.load(p) for p in sorted(Path('results/unscaled_temporal').glob('S*R*.npz'))];x=np.concatenate([a['x'] for a in items]);pos=np.concatenate([a['positions'] for a in items]);y=np.concatenate([a['labels'] for a in items]);g=np.concatenate([np.repeat(int(a['subject']),len(a['labels'])) for a in items]);runs=np.concatenate([np.repeat(int(a['run']),len(a['labels'])) for a in items]);starts=np.concatenate([a['starts'] for a in items]);np.savez(root/'trial_metadata.npz',labels=y,subjects=g,runs=runs,starts=starts)
sets=json.loads(Path('results/strict_features/training_sets.json').read_text());device='mps' if torch.backends.mps.is_available() else 'cpu';model=load_encoder('../universal-brain-base',device='eeg',progress=False).eval().to(device);start=time.perf_counter()
for tr in sets:
 key='-'.join(map(str,tr));d=np.load(Path('results/strict_features/scalers')/(key+'.npz'));center=d['center'];scale=d['scale']
 for window in range(4):
  dest=root/str(window);dest.mkdir(exist_ok=True);path=dest/(key+'.npy')
  if path.exists():continue
  result=np.empty((len(x),12,768),np.float32)
  for i in range(0,len(x),8):
   count=min(8,len(x)-i);z=np.clip((x[i:i+count,window]-center[None,:,None])/scale[None,:,None],-20,20).astype(np.float32);captured={k:[] for k in range(12)}
   def hook(k):
    def f(module,args,o):
     o=o[0] if isinstance(o,tuple) else o
     if o.shape[0]!=1 or o.shape[1]%260:raise ValueError('Unexpected packed temporal shape')
     captured[k].append(o.reshape(-1,260,768)[:,:-4,:].mean(1).detach().cpu().numpy())
    return f
   handles=[layer.register_forward_hook(hook(int(k))) for k,layer in model.model.encoder.layers.items()]
   with torch.inference_mode():model(x=torch.from_numpy(z),channel_positions=torch.from_numpy(pos[i:i+count]))
   for h in handles:h.remove()
   for k in range(12):
    data=np.concatenate(captured[k],axis=0)
    if len(data)!=count:raise ValueError('Unexpected packed sample count')
    result[i:i+count,k]=data
  tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as out:np.save(out,result)
  tmp.replace(path);print(json.dumps({'training':tr,'window':window,'seconds':time.perf_counter()-start,'peak_rss':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
