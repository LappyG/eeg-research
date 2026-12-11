"""Phase 0: behaviour-only ceilings for subjective_error = reproduced - physical duration.
Input: trial-level behaviour CSV from the public G-Node dataset doi:10.12751/g-node.89s154 (CC0). No EEG, no model inference."""
import json,sys,pandas as pd,numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
root=Path(__file__).resolve().parents[1]; d=pd.read_csv(root/'data/behavior/baykan2024_allAverageDat_beh.csv')
out={}; out['n_trials']=len(d); out['n_subjects']=int(d.SubName.nunique())
assert np.allclose(d.rep_err,d.RP-d.targetDur,atol=1e-3)   # target definition check
out['trials_per_subject']=d.groupby('SubName').size().agg(['min','median','max']).tolist()
out['durations_ms']=sorted(int(x) for x in d.targetDur.unique())
g=d.groupby(['SubName','cond','targetDur']).rep_err
out['median_trials_per_subject_cond_duration_cell']=float(g.size().median()); out['median_within_cell_sd_ms']=float(g.std().median())
out['mean_abs_error_ms']=float(d.rep_err.abs().mean())
tot=((d.rep_err-d.rep_err.mean())**2).sum()
def r2cell(keys): m=d.groupby(keys).rep_err.transform('mean'); return float(1-((d.rep_err-m)**2).sum()/tot)
out['insample_R2_cell_means']={'duration':r2cell(['targetDur']),'duration+cond':r2cell(['targetDur','cond']),'subject+duration+cond':r2cell(['SubName','targetDur','cond'])}
out['error_mean_sd_by_cond_duration']={f'{c}_{t}':[float(m),float(s)] for (c,t),(m,s) in d.groupby(['cond','targetDur']).rep_err.agg(['mean','std']).iterrows()}
d=d.sort_values(['SubName','cond','trialnum']).reset_index(drop=True)
for c,s in (('prev_dur','targetDur'),('prev_rp','RP'),('prev_err','rep_err')): d[c]=d.groupby(['SubName','cond'])[s].shift(1)
d=d.dropna(subset=['prev_dur']).copy(); d['lpd']=np.log(d.prev_dur); d['lpr']=np.log(d.prev_rp.clip(lower=50))
d['IR']=(d.cond=='IR').astype(float); d['upper']=(d.group=='Upper').astype(float); d['tn']=d.trialnum/720
oh=pd.get_dummies(d.targetDur).values.astype(float); y=d.rep_err.values
def r2(a,p): return 1-((a-p)**2).sum()/((a-a.mean())**2).sum()
sets={'duration_only':[],'duration+condition+block_order':['IR','upper'],'+previous_duration':['IR','upper','lpd'],'+previous_duration+previous_reproduction':['IR','upper','lpd','lpr'],'+trial_index':['IR','upper','lpd','lpr','tn']}
out['LOSO_behaviour_baselines']={}; sm=d.groupby('SubName').rep_err.transform('mean').values
for nm,cols in sets.items():
    A=np.hstack([d[cols].values,oh]) if cols else oh; P=np.zeros(len(d))
    for s in d.SubName.unique():
        te=(d.SubName==s).values; P[te]=Ridge(1.0).fit(A[~te],y[~te]).predict(A[te])
    Pm=pd.Series(P).groupby(d.SubName.values).transform('mean').values
    out['LOSO_behaviour_baselines'][nm]={'R2_raw':float(r2(y,P)),'R2_after_removing_subject_means':float(r2(y-sm,P-Pm))}
d['cellm']=d.groupby(['cond','targetDur']).rep_err.transform('mean'); res=d.rep_err-d.cellm
out['residual_after_cell_means']={'variance_ms2':float(res.var()),'sd_ms':float(res.std()),'between_subject_share':float(res.groupby(d.SubName).transform('mean').var()/res.var())}
d['res']=res; d['pres']=d.groupby(['SubName','cond']).res.shift(1); x=d.dropna(subset=['pres'])
a=x.res-x.groupby('SubName').res.transform('mean'); b=x.pres-x.groupby('SubName').pres.transform('mean'); out['lag1_autocorr_subject_centered_residual']=float(np.corrcoef(a,b)[0,1])
(root/'results/phase0_behavior_baseline.json').write_text(json.dumps(out,indent=1)); print(json.dumps({k:v for k,v in out.items() if k!='error_mean_sd_by_cond_duration'},indent=1))
