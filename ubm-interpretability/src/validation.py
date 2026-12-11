"""Subject-disjoint nested EEG validation helpers."""
import numpy as np
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

def permute_trials(y, subjects, runs, rng):
    """Circularly shift complete trial labels within recording; assumes stationarity and circular exchangeability."""
    result=np.array(y,copy=True)
    for s,r in sorted(set(zip(subjects,runs))):
        ix=np.flatnonzero((subjects==s)&(runs==r));result[ix]=np.roll(result[ix],int(rng.integers(0,len(ix))))
    return result

def validate_groups(train,test,groups):
    if set(groups[train]) & set(groups[test]): raise ValueError('Subject leakage')

def load_cache(folder):
    from pathlib import Path
    files=sorted(Path(folder).glob('S*R*.npz'))
    if len(files)!=36:raise ValueError(f'Expected 36 recordings in {folder}; found {len(files)}')
    d=[np.load(p) for p in files]
    X=np.concatenate([q['features'] for q in d]); y=np.concatenate([q['labels'] for q in d]); subject=np.concatenate([np.repeat(int(q['subject']),len(q['labels'])) for q in d]); run=np.concatenate([np.repeat(int(q['run']),len(q['labels'])) for q in d]); starts=np.concatenate([q['starts'] for q in d]);
    return X,y,subject,run,starts

def logistic(C):return make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=300,solver='liblinear',random_state=42))

def _outer_fit(X,y,groups,tr,te,cs):
    validate_groups(tr,te,groups)
    layers=X.shape[1];inner=list(GroupKFold(n_splits=3).split(X[tr],y[tr],groups[tr]));scores=np.zeros((layers,len(cs))); predictions=np.zeros((len(te),layers),dtype=np.int8)
    for layer in range(layers):
        for j,c in enumerate(cs):
            vals=[]
            for a,b in inner:
                validate_groups(tr[a],tr[b],groups);model=logistic(c);model.fit(X[tr[a],layer],y[tr[a]]);vals.append(balanced_accuracy_score(y[tr[b]],model.predict(X[tr[b],layer])))
            scores[layer,j]=np.mean(vals)
        best=int(np.argmax(scores[layer]));model=logistic(cs[best]);model.fit(X[tr,layer],y[tr]);predictions[:,layer]=model.predict(X[te,layer])
    layer,cidx=np.unravel_index(np.argmax(scores),scores.shape)
    return te,predictions,int(layer),{'subject':int(groups[te][0]),'layer':int(layer+1),'C':cs[int(cidx)],'inner_score':float(scores[layer,cidx])}

def nested_loso(X,y,groups,cs=(0.01,1.0)):
    from joblib import Parallel, delayed
    import os
    n,layers,_=X.shape;individual=np.zeros((n,layers),dtype=np.int8);selected=np.zeros(n,dtype=np.int8);choices=[]
    splits=list(LeaveOneGroupOut().split(X,y,groups))
    jobs=int(os.environ.get('UBM_CV_JOBS','1'))
    fits=Parallel(n_jobs=jobs)(delayed(_outer_fit)(X,y,groups,tr,te,cs) for tr,te in splits)
    for te,pred,layer,choice in fits:individual[te]=pred;selected[te]=pred[:,layer];choices.append(choice)
    return individual,selected,choices

def subject_scores(y,pred,groups):
    return np.array([balanced_accuracy_score(y[groups==s],pred[groups==s]) for s in np.unique(groups)])
