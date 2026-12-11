"""Per-channel robust statistics fit exclusively on specified training subjects."""
import numpy as np

def fit_training_scaler(x,subjects,training_subjects):
 mask=np.isin(subjects,training_subjects)
 if not mask.any():raise ValueError('No training subjects')
 values=x[mask].transpose(1,0,2).reshape(x.shape[1],-1)
 q=np.percentile(values,[25,50,75],axis=1)
 center=q[1].astype('float32');scale=(q[2]-q[0]).astype('float32');scale[scale==0]=1
 return center,scale
