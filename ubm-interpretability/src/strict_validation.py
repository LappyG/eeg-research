"""Nested subject CV over fold-specific, train-normalized UBM embeddings."""
from pathlib import Path
import os
import numpy as np
from joblib import Parallel,delayed
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score
from validation import logistic,validate_groups

def key(subjects):return '-'.join(map(str,sorted(set(subjects))))

def training_features(root,groups,indices):
 group_key=key(groups[indices]);statfile=Path('results/strict_features/scalers')/(group_key+'.npz')
 with np.load(statfile) as meta:
  actual=tuple(map(int,meta['training_subjects']))
  if actual!=tuple(sorted(set(map(int,groups[indices])))):raise ValueError('Scaler training subjects do not match fold')
 return np.load(root/(group_key+'.npy'),mmap_mode='r')

def fold_fit(root,y,g,tr,te,cs):
 validate_groups(tr,te,g);outer_key=key(g[tr]);outer=training_features(root,g,tr); layers=outer.shape[1]; inner=[]
 for a,b in GroupKFold(3).split(outer[tr],y[tr],g[tr]):
  a=tr[a];b=tr[b];validate_groups(a,b,g);z=training_features(root,g,a);inner.append((a,b,z))
 scores=np.zeros((layers,len(cs)));pred=np.empty((len(te),layers),dtype=np.int8)
 for layer in range(layers):
  for j,c in enumerate(cs):
   vals=[]
   for a,b,z in inner:
    model=logistic(c);model.fit(z[a,layer],y[a]);vals.append(balanced_accuracy_score(y[b],model.predict(z[b,layer])))
   scores[layer,j]=np.mean(vals)
  best=int(np.argmax(scores[layer]));model=logistic(cs[best]);model.fit(outer[tr,layer],y[tr]);pred[:,layer]=model.predict(outer[te,layer])
 layer,cidx=np.unravel_index(np.argmax(scores),scores.shape)
 return te,pred,int(layer),{'subject':int(g[te][0]),'layer':int(layer+1),'C':cs[int(cidx)],'inner_score':float(scores[layer,cidx])}

def strict_nested(root,y,g,cs=(.01,1.0),jobs=1):
 root=Path(root);n=len(y);individual=np.zeros((n,12),np.int8);selected=np.zeros(n,np.int8);choices=[]
 splits=list(LeaveOneGroupOut().split(np.zeros(n),y,g))
 fits=Parallel(n_jobs=jobs)(delayed(fold_fit)(root,y,g,tr,te,cs) for tr,te in splits)
 for te,pred,layer,choice in fits:individual[te]=pred;selected[te]=pred[:,layer];choices.append(choice)
 return individual,selected,choices
