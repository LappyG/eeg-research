"""Nested subject-grouped probe comparison on each fold's linear-selected layer."""
import os,sys,time,json,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,'src')
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
from validation import load_cache,subject_scores,logistic,validate_groups
warnings.filterwarnings('ignore',category=ConvergenceWarning)
X,y,groups,runs,starts=load_cache('results/activations');nested=json.load(open('results/metrics/phase2/nested.json')); choices={d['subject']:d['layer']-1 for d in nested['choices']}; output={};start=time.perf_counter()
def build(kind,h):
 if kind=='linear':return logistic(h)
 pca=PCA(n_components=16,svd_solver='randomized',random_state=42)
 if kind=='quadratic':return make_pipeline(StandardScaler(),pca,PolynomialFeatures(2,include_bias=False),StandardScaler(),LogisticRegression(C=h,solver='liblinear',max_iter=500,random_state=42))
 return make_pipeline(StandardScaler(),pca,StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),alpha=h,max_iter=200,random_state=42,early_stopping=False))
for kind,params in [('linear',[.01,1.]),('quadratic',[.01,1.]),('mlp',[.1,10.])]:
 pred=np.zeros(len(y),dtype=int); selected=[]
 for tr,te in LeaveOneGroupOut().split(X,y,groups):
  validate_groups(tr,te,groups);layer=choices[int(groups[te][0])];z=X[:,layer,:]; scores=[]
  for h in params:
   inner=[]
   for a,b in GroupKFold(n_splits=3).split(z[tr],y[tr],groups[tr]):
    model=build(kind,h);model.fit(z[tr[a]],y[tr[a]]);inner.append(balanced_accuracy_score(y[tr[b]],model.predict(z[tr[b]])))
   scores.append(np.mean(inner))
  h=params[int(np.argmax(scores))];model=build(kind,h);model.fit(z[tr],y[tr]);pred[te]=model.predict(z[te]);selected.append({'subject':int(groups[te][0]),'layer':layer+1,'parameter':h})
 np.save(f'results/metrics/phase2/pred_probe_{kind}.npy',pred)
 score=subject_scores(y,pred,groups);output[kind]={'mean':float(score.mean()),'subject_scores':score.tolist(),'selected':selected};print(kind,output[kind]['mean'],'seconds',round(time.perf_counter()-start),flush=True)
 Path('results/metrics/phase2/nonlinear.json').write_text(json.dumps(output,indent=2))
output['runtime_seconds']=time.perf_counter()-start
Path('results/metrics/phase2/nonlinear.json').write_text(json.dumps(output,indent=2))
