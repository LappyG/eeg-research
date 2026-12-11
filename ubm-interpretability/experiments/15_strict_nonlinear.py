import os,sys,time,json,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
from validation import subject_scores,logistic
from strict_validation import key
warnings.filterwarnings('ignore',category=ConvergenceWarning)
r=Path('results/metrics/phase2/strict');m=np.load('results/strict_features/trial_metadata.npz');y=m['labels'];g=m['subjects'];choices=json.loads((r/'pretrained_observed.json').read_text())['choices'];layers={d['subject']:d['layer']-1 for d in choices};root=Path('results/strict_features/pretrained');out={};start=time.perf_counter()
def build(kind,h):
 if kind=='linear':return logistic(h)
 pca=PCA(n_components=16,svd_solver='randomized',random_state=42)
 if kind=='quadratic':return make_pipeline(StandardScaler(),pca,PolynomialFeatures(2,include_bias=False),StandardScaler(),LogisticRegression(C=h,solver='liblinear',max_iter=500,random_state=42))
 return make_pipeline(StandardScaler(),pca,StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),alpha=h,max_iter=200,random_state=42))
for kind,params in [('linear',[.01,1.]),('quadratic',[.01,1.]),('mlp',[.1,10.])]:
 pred=np.zeros(len(y),dtype=int)
 for tr,te in LeaveOneGroupOut().split(np.zeros(len(y)),y,g):
  layer=layers[int(g[te][0])];vals=[]
  inners=[]
  for a,b in GroupKFold(3).split(np.zeros(len(tr)),y[tr],g[tr]):
   a=tr[a];b=tr[b];z=np.load(root/(key(g[a])+'.npy'),mmap_mode='r');inners.append((a,b,z))
  for h in params:
   acc=[]
   for a,b,z in inners:
    mod=build(kind,h);mod.fit(z[a,layer],y[a]);acc.append(balanced_accuracy_score(y[b],mod.predict(z[b,layer])))
   vals.append(np.mean(acc))
  z=np.load(root/(key(g[tr])+'.npy'),mmap_mode='r');mod=build(kind,params[int(np.argmax(vals))]);mod.fit(z[tr,layer],y[tr]);pred[te]=mod.predict(z[te,layer])
 score=subject_scores(y,pred,g);out[kind]={'mean':float(score.mean()),'subject_scores':score.tolist()};np.save(r/('pred_probe_'+kind+'.npy'),pred);(r/'nonlinear.json').write_text(json.dumps(out,indent=2));print(kind,out[kind]['mean'],round(time.perf_counter()-start),flush=True)
