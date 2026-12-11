"""Held-out subject evaluation; all scalers are fitted on training subjects only."""
from pathlib import Path
import json,csv
import numpy as np
import yaml
cfg=yaml.safe_load(Path("configs/pilot.yaml").read_text())
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score,roc_auc_score
from sklearn.dummy import DummyClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
items=[np.load(p) for p in sorted(Path('results/activations').glob('S*R*.npz'))]
if len(items)!=len(cfg['subjects'])*len(cfg['runs']):raise RuntimeError('Incomplete cache')
x=np.concatenate([a['features'] for a in items]); spec=np.concatenate([a['spectral'] for a in items]); y=np.concatenate([a['labels'] for a in items]); sub=np.concatenate([np.full(len(a['labels']),int(a['subject'])) for a in items])
train=np.isin(sub,cfg['train_subjects']); valid=np.isin(sub,cfg['validation_subjects']); test=np.isin(sub,cfg['test_subjects'])
assert not (set(sub[train])&set(sub[test]))
rows=[]
for name,features in [('majority',None),('spectral',spec)]+[(f'layer_{i}',x[:,i,:]) for i in range(12)]:
 X=np.zeros((len(y),1)) if features is None else features
 model=DummyClassifier(strategy='most_frequent') if features is None else make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000,random_state=42))
 model.fit(X[train],y[train]); pred=model.predict(X[test]); proba=model.predict_proba(X[test])[:,1]
 subject_scores={str(int(s)):float(balanced_accuracy_score(y[test][sub[test]==s],pred[sub[test]==s])) for s in np.unique(sub[test])}
 rng=np.random.default_rng(42); draws=[]; unique=np.unique(sub[test]); test_indices=np.flatnonzero(test); all_pred=np.empty(len(y),dtype=int); all_pred[test_indices]=pred
 for _ in range(2000):
  sampled=rng.choice(unique,size=len(unique),replace=True)
  idx=np.concatenate([np.flatnonzero(test & (sub==s)) for s in sampled])
  if len(np.unique(y[idx]))==2: draws.append(balanced_accuracy_score(y[idx],all_pred[idx]))
 lo,hi=np.percentile(draws,[2.5,97.5])
 rows.append(dict(model=name,balanced_accuracy=balanced_accuracy_score(y[test],pred),macro_f1=f1_score(y[test],pred,average='macro'),auroc=roc_auc_score(y[test],proba),ci_low=lo,ci_high=hi,subject_balanced_accuracy=json.dumps(subject_scores)))
# Permute training labels within subject to preserve each subject's class balance.
rng_control=np.random.default_rng(42)
y_perm=y.copy()
for subject in np.unique(sub[train]):
 idx=np.flatnonzero(train & (sub==subject)); y_perm[idx]=rng_control.permutation(y_perm[idx])
controls=[]
for i in range(12):
 model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000,random_state=42))
 model.fit(x[train,i,:],y_perm[train]); pred=model.predict(x[test,i,:])
 controls.append({'layer':i+1,'balanced_accuracy':float(balanced_accuracy_score(y[test],pred))})
Path('results/metrics').mkdir(parents=True,exist_ok=True)
Path('results/metrics/random_label_control.json').write_text(json.dumps(controls,indent=2))
with open('results/metrics/pilot_metrics.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
meta={'subjects':{'train':sorted(set(sub[train].tolist())),'validation':sorted(set(sub[valid].tolist())),'test':sorted(set(sub[test].tolist()))},'counts':{'train':int(train.sum()),'validation':int(valid.sum()),'test':int(test.sum())},'class_counts':{str(k):int((y==k).sum()) for k in (0,1)},'warnings':['Two test subjects only; exploratory.','Subject pretraining overlap uncertain; full study appears in extended training configuration.','Four-second windows are shorter than pretraining windows.','Visual cues and motor execution are confounded.']}
Path('results/metrics/pilot_metadata.json').write_text(json.dumps(meta,indent=2))
plt.figure(figsize=(8,4.5)); plt.plot(range(1,13),[r['balanced_accuracy'] for r in rows[2:]],marker='o',label='Linear probe');plt.axhline(rows[0]['balanced_accuracy'],color='gray',ls='--',label='Majority');plt.axhline(rows[1]['balanced_accuracy'],color='darkorange',ls=':',label='Spectral features');plt.ylim(0,1);plt.xlabel('Transformer layer');plt.ylabel('Held-out subject balanced accuracy');plt.title('EEG left vs right movement: exploratory pilot');plt.legend();plt.tight_layout();plt.savefig('results/figures/layerwise.png',dpi=180);plt.savefig('results/figures/layerwise.svg')
print(json.dumps({'metadata':meta,'metrics':rows},indent=2))
