"""Rapid geometry analysis of cached UBM activations. No model passes, no training of the network, no permutations."""
import os,time,glob,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
os.environ['MPLCONFIGDIR']=os.path.abspath('.mpl')
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
T0=time.perf_counter(); OUT=Path('results/geometry_pilot'); OUT.mkdir(parents=True,exist_ok=True)
BUDGET=60; notes=[]
def left(): return BUDGET-(time.perf_counter()-T0)

def load(d):
    fs=sorted(glob.glob(f'{d}/S*.npz')); Z=[np.load(f) for f in fs]
    return (np.concatenate([z['features'] for z in Z]),np.concatenate([z['labels'] for z in Z]),
            np.concatenate([[int(z['subject'])]*len(z['labels']) for z in Z]),np.concatenate([[int(z['run'])]*len(z['labels']) for z in Z]),
            np.concatenate([z['starts'] for z in Z]),len(fs))
F,y,sub,run,starts,nf=load('results/activations'); N,NL,D=F.shape; subs=np.unique(sub); runs=np.unique(run)
print(F.shape,nf)
sets={'pretrained':F}
prov={}
for seed in (11,22,33):
    p=f'results/activations_random/{seed}'; fs=sorted(glob.glob(p+'/S*.npz'))
    if len(fs)!=36: prov[seed]=f'INCOMPLETE ({len(fs)} files)'; continue
    R,yr,sr,rr,st,_=load(p)
    ok=(R.shape==F.shape and (yr==y).all() and (sr==sub).all() and (rr==run).all() and np.allclose(st,starts) and np.isfinite(R).all())
    ident=bool(np.allclose(R,F))
    prov[seed]=f'files=36, labels/subject/run/window-starts identical to pretrained cache: {ok}; features identical to pretrained: {ident}'
    if ok and not ident: sets[f'random{seed}']=R
src=open('experiments/03_random_models.py').read()
prov['script']=('03_random_models.py uses load_encoder(..., load_weights=False, random_init_seed=seed) with the same processor/pooling'
                if 'load_weights=False' in src and 'random_init_seed=seed' in src else 'script check FAILED')

def pca(X,k=None):
    Xc=X-X.mean(0); U,S,Vt=np.linalg.svd(Xc,full_matrices=False); return Xc,U,S,Vt
def spectrum(X):
    Xc,U,S,Vt=pca(X); ev=S**2/(S**2).sum()
    return dict(erank_entropy=float(np.exp(-(ev[ev>0]*np.log(ev[ev>0])).sum())),participation_ratio=float(1/(ev**2).sum()),
                pc1=float(ev[0]),top5=float(ev[:5].sum()),top10=float(ev[:10].sum()),n90=int((np.cumsum(ev)<0.9).sum()+1),ev=ev)
def cosine(X):
    out={}
    for name,Z in (('raw',X),('centered',X-X.mean(0))):
        Zn=Z/np.linalg.norm(Z,axis=1,keepdims=True); C=Zn@Zn.T
        ss=sub[:,None]==sub[None]; sl=y[:,None]==y[None]; sr=run[:,None]==run[None]; iu=np.triu(np.ones_like(C,bool),1)
        for cn,m in (('SS_SM',ss&sl),('SS_DM',ss&~sl),('DS_SM',~ss&sl),('DS_DM',~ss&~sl),('SS_SM_crossrun',ss&sl&~(sr)),('SS_DM_crossrun',ss&~sl&~sr)):
            out[f'{name}_{cn}']=float(C[m&iu].mean())
    return out
# balanced decomposition on (subject,label,run) cell means
cells=np.full((len(subs),2,len(runs)),-1)
def decomp(X):
    M=np.zeros((len(subs),2,len(runs),X.shape[1])); cnt=np.zeros((len(subs),2,len(runs)))
    for i,s in enumerate(subs):
        for j in (0,1):
            for k,r in enumerate(runs):
                m=(sub==s)&(y==j)&(run==r); cnt[i,j,k]=m.sum()
                if m.sum(): M[i,j,k]=X[m].mean(0)
    assert (cnt>0).all(),'empty cell'
    g=M.mean((0,1,2)); a=M.mean((1,2))-g; b=M.mean((0,2))-g; c=M.mean((0,1))-g
    ab=M.mean(2)-g-a[:,None]-b[None]; ac=M.mean(1)-g-a[:,None]-c[None]; bc=M.mean(0)-g-b[:,None]-c[None]
    full=M-g-a[:,None,None]-b[None,:,None]-c[None,None,:]-ab[:,:,None]-ac[:,None,:]-bc[None]
    I,J,K=M.shape[:3]
    ss={'subject':K*J*(a**2).sum(),'movement':I*K*(b**2).sum(),'run':I*J*(c**2).sum(),'subject_x_movement':K*(ab**2).sum(),
        'subject_x_run':J*(ac**2).sum(),'movement_x_run':I*(bc**2).sum(),'residual(s x m x r)':(full**2).sum()}
    df={'subject':I-1,'movement':J-1,'run':K-1,'subject_x_movement':(I-1)*(J-1),'subject_x_run':(I-1)*(K-1),'movement_x_run':(J-1)*(K-1),'residual(s x m x r)':(I-1)*(J-1)*(K-1)}
    tot=sum(ss.values()); res={k:float(v/tot) for k,v in ss.items()}
    perdf={k:float(ss[k]/df[k]/(ss['residual(s x m x r)']/df['residual(s x m x r)'])) for k in ss if k!='residual(s x m x r)'}
    Xc=X-X.mean(0); within=0
    for i,s in enumerate(subs):
        for j in (0,1):
            for k,r in enumerate(runs):
                m=(sub==s)&(y==j)&(run==r); within+=((X[m]-M[i,j,k])**2).sum()
    res['_trial_within_cell_share_of_total']=float(within/(Xc**2).sum()); return res,perdf
def cka_mat(Xs):
    Z=[x-x.mean(0) for x in Xs]; G=[z@z.T for z in Z]; n=[np.linalg.norm(g) for g in G]
    return np.array([[ (G[i]*G[j]).sum()/(n[i]*n[j]) for j in range(len(Z))] for i in range(len(Z))])
def bal(yt,p): return 0.5*((p[yt==1]==1).mean()+(p[yt==0]==0).mean())
def loso(X):
    """Variants (all scalers/centering from training subjects only unless flagged DIAGNOSTIC):
    A raw: train-fit z-score. B train-subject-centered: each TRAIN subject's own mean removed; test subject only gets train-global-mean (permitted).
    C DIAGNOSTIC: test subject's own unlabeled mean removed (uses test-subject data, not permitted).
    D DIAGNOSTIC: test-subject mean from calibration run R03 only (unlabeled), evaluated on runs 7,11 ."""
    res={v:[] for v in 'ABCD'}
    for s in subs:
        tr=sub!=s; te=sub==s; Xtr=X[tr]; Xte=X[te]
        gm=Xtr.mean(0); trc=Xtr-np.array([Xtr[sub[tr]==u].mean(0) for u in sub[tr]]) if False else None
        sm={u:X[sub==u].mean(0) for u in subs if u!=s}
        Xtr_c=np.stack([X[i]-sm[sub[i]] for i in np.where(tr)[0]]); ytr=y[tr]
        def fit(A,B,yt,yb):
            mu=A.mean(0); sd=A.std(0)+1e-6; clf=LogisticRegression(C=0.1,max_iter=300).fit((A-mu)/sd,yt); return bal(yb,clf.predict((B-mu)/sd))
        res['A'].append(fit(Xtr,Xte,y[tr],y[te]))
        res['B'].append(fit(Xtr_c,Xte-gm+0,ytr,y[te]))  # test only shifted by train-global mean (shift constant => no test info)
        res['C'].append(fit(Xtr_c,Xte-Xte.mean(0),ytr,y[te]))
        cal=(run[te]==3); ev=~cal
        res['D'].append(fit(Xtr_c,Xte[ev]-Xte[cal].mean(0),ytr,y[te][ev]))
    return {v:(float(np.mean(a)),float(np.std(a)/np.sqrt(len(a)))) for v,a in res.items()}
def separation(X):
    """Descriptive (no prediction): movement centroid distance / pooled within-class SD, before and after removing each subject's own mean."""
    out={}
    for nm,Z in (('raw',X),('subj_centered',np.stack([X[i]-X[sub==sub[i]].mean(0) for i in range(len(X))]))):
        d=np.linalg.norm(Z[y==1].mean(0)-Z[y==0].mean(0)); w=np.sqrt(np.mean([((Z[y==c]-Z[y==c].mean(0))**2).sum(1).mean() for c in (0,1)])); out[nm]=float(d/w)
    return out

R={}; 
for nm,X0 in sets.items():
    t=time.perf_counter(); R[nm]=dict(spec=[],cos=[],var=[],perdf=[],sep=[],loso=[])
    for l in range(NL):
        X=X0[:,l]; sp=spectrum(X); R[nm]['spec'].append(sp); R[nm]['cos'].append(cosine(X))
        v,p=decomp(X); R[nm]['var'].append(v); R[nm]['perdf'].append(p); R[nm]['sep'].append(separation(X))
    R[nm]['cka']=cka_mat([X0[:,l] for l in range(NL)])
    print(nm,'geometry',round(time.perf_counter()-t,1),'s; elapsed',round(time.perf_counter()-T0,1))
# predictive part only for pretrained (+random if time remains)
for nm in R:
    if left()<(12 if nm=='pretrained' else 10): notes.append(f'LOSO centering evaluation skipped for {nm} (runtime budget)'); continue
    t=time.perf_counter(); R[nm]['loso']=[]
    for l in range(NL):
        if left()<5: notes.append(f'LOSO for {nm} stopped at layer {l} (runtime budget)'); break
        R[nm]['loso'].append(loso(sets[nm][:,l]))
    print(nm,'loso',round(time.perf_counter()-t,1),'s; elapsed',round(time.perf_counter()-T0,1))
# ---------- figures (pretrained) ----------
P=sets['pretrained']; cm=plt.get_cmap('tab20')
fig,ax=plt.subplots(2,12,figsize=(36,6.4))
for l in range(NL):
    Xc,U,S,_=pca(P[:,l]); pcs=U[:,:2]*S[:2]; ev=S**2/(S**2).sum()
    for r,(lab,cmap) in enumerate(((sub,'tab20'),(y,'coolwarm'))):
        a=ax[r,l]; a.scatter(pcs[:,0],pcs[:,1],c=lab,cmap=cmap,s=6,alpha=.7); a.set_xticks([]);a.set_yticks([])
        if r==0: a.set_title(f'L{l+1}  PC1 {ev[0]:.0%} PC2 {ev[1]:.0%}',fontsize=11)
ax[0,0].set_ylabel('subject',fontsize=13); ax[1,0].set_ylabel('movement',fontsize=13)
fig.suptitle('PCA of 540 windows per layer (pretrained UBM); top: colored by subject (12), bottom: by movement class'); fig.tight_layout(); fig.savefig(OUT/'pca_by_layer.png',dpi=70); plt.close(fig)
L=np.arange(1,NL+1)
fig,ax=plt.subplots(2,3,figsize=(16,8))
for nm in R:
    kw=dict(lw=2.5,c='k') if nm=='pretrained' else dict(lw=1,alpha=.6)
    ax[0,0].plot(L,[s['erank_entropy'] for s in R[nm]['spec']],label=nm,**kw)
    ax[0,1].plot(L,[s['pc1'] for s in R[nm]['spec']],**kw)
    ax[0,2].plot(L,[c['centered_DS_SM']-c['centered_DS_DM'] for c in R[nm]['cos']],**kw)
    ax[1,0].plot(L,[v['subject'] for v in R[nm]['var']],**kw)
    ax[1,1].plot(L,[v['movement'] for v in R[nm]['var']],**kw)
    ax[1,2].plot(L[:len(R[nm]['loso'])],[q['A'][0] for q in R[nm]['loso']],**kw)
for a,t in zip(ax.ravel(),['effective rank (entropy)','PC1 explained variance','cosine: DS-same-move minus DS-diff-move (centered)','share of cell-mean variance: subject','share: movement','LOSO balanced acc (raw, linear probe)']): a.set_title(t,fontsize=10); a.set_xlabel('layer')
ax[0,0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'layerwise_metrics.png',dpi=80); plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(13,5))
for l in (0,3,7,11): ax[0].loglog(np.arange(1,len(R['pretrained']['spec'][l]['ev'])+1),R['pretrained']['spec'][l]['ev'],label=f'L{l+1}')
ax[0].set_title('normalized variance spectrum (pretrained)'); ax[0].legend()
ax[1].set_title('layerwise cumulative explained variance (first 20 PCs)')
for l in range(NL): ax[1].plot(np.cumsum(R['pretrained']['spec'][l]['ev'][:20]),label=f'L{l+1}',c=cm(l))
ax[1].legend(fontsize=6,ncol=2); fig.tight_layout(); fig.savefig(OUT/'spectra.png',dpi=80); plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4.5)); im=ax[0].imshow(R['pretrained']['cka'],vmin=0,vmax=1,cmap='viridis'); ax[0].set_title('linear CKA, pretrained'); plt.colorbar(im,ax=ax[0])
rk=[k for k in R if k.startswith('random')]
if rk: Ck=np.mean([R[k]['cka'] for k in rk],0); im=ax[1].imshow(Ck,vmin=0,vmax=1,cmap='viridis'); ax[1].set_title(f'linear CKA, random-init mean of {len(rk)} seeds'); plt.colorbar(im,ax=ax[1])
fig.tight_layout(); fig.savefig(OUT/'cka.png',dpi=80); plt.close(fig)
# ---------- save + report ----------
def ser(o):
    if isinstance(o,dict): return {k:ser(v) for k,v in o.items() if k!='ev'}
    if isinstance(o,(list,tuple)): return [ser(v) for v in o]
    if isinstance(o,np.ndarray): return o.tolist()
    return o
json.dump(ser(R),open(OUT/'geometry_results.json','w'),indent=1); json.dump(prov,open(OUT/'random_provenance.json','w'),indent=1)
def tab(head,rows): return '| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(r)+' |' for r in rows)+'\n'
f2=lambda x:f'{x:.3f}'; Rp=R['pretrained']; md=[]
md.append('# UBM geometry pilot (exploratory)\n\nCached pooled activations only: 36 recordings, 12 subjects x 3 runs, 540 windows, 12 layers x 768 dims. No new forward passes, no training of the network, no permutation tests. All results are descriptive/exploratory; none supports a biological or causal claim.\n')
md.append('Caveats: activations were cached with the official processor, which scales each recording separately (a per-recording robust scaler, see research_log), so recording-level offsets may already be partly removed. Windows within a recording are temporally adjacent and not independent. Only 12 subjects, 3 runs each. Movement is confounded with visual cue (see pilot_report).\n')
md.append('## 1. Spectra / effective rank (pretrained)\n'+tab(['layer','eff. rank (entropy)','participation ratio','PC1','top-5','top-10','#PC for 90%'],[[str(l+1),f'{s["erank_entropy"]:.1f}',f'{s["participation_ratio"]:.1f}',f2(s['pc1']),f2(s['top5']),f2(s['top10']),str(s['n90'])] for l,s in enumerate(Rp['spec'])]))
md.append('## 2. Cosine similarity of window vectors (pretrained)\nMean over unordered window pairs. `raw`: uncentered; `ctr`: after subtracting the layer-wise global mean (removes the shared mean direction that dominates raw cosines). SS=same subject, DS=different subject, SM=same movement, DM=different movement.\n'+
 tab(['layer','raw SS-SM','raw SS-DM','raw DS-SM','raw DS-DM','ctr SS-SM','ctr SS-DM','ctr DS-SM','ctr DS-DM'],[[str(l+1)]+[f2(c[f'{a}_{b}']) for a in ('raw','centered') for b in ('SS_SM','SS_DM','DS_SM','DS_DM')] for l,c in enumerate(Rp['cos'])])+
 '\nSame-subject pairs restricted to different recordings (removes within-recording temporal adjacency), centered:\n'+tab(['layer','SS-SM cross-run','SS-DM cross-run','DS-SM','DS-DM'],[[str(l+1),f2(c['centered_SS_SM_crossrun']),f2(c['centered_SS_DM_crossrun']),f2(c['centered_DS_SM']),f2(c['centered_DS_DM'])] for l,c in enumerate(Rp['cos'])]))
md.append('## 3. Balanced variance decomposition (pretrained)\nWindows averaged into the 72 fully crossed (subject x movement x run) cells (balanced; every cell non-empty), then a sum-of-squares decomposition over all 768 dims. Shares sum to 1 over the 7 effects. `s x m x r` is the residual (no replicate within cell, so it mixes three-way interaction and cell-mean noise). Last column: share of total window-level variance that is within-cell (trial-to-trial). `F/df` columns = (SS/df)/(residual SS/df); descriptive ratios, not tested.\n'+
 tab(['layer','subject','movement','run','subj x mov','subj x run','mov x run','residual','within-cell share','F/df subj','F/df mov'],[[str(l+1)]+[f2(v[k]) for k in ('subject','movement','run','subject_x_movement','subject_x_run','movement_x_run','residual(s x m x r)','_trial_within_cell_share_of_total')]+[f'{p["subject"]:.1f}',f'{p["movement"]:.2f}'] for l,(v,p) in enumerate(zip(Rp['var'],Rp['perdf']))]))
ck=Rp['cka']; adj=[ck[i,i+1] for i in range(NL-1)]
md.append('## 4. Linear CKA across layers (pretrained)\nAdjacent-layer CKA: '+', '.join(f'L{i+1}-L{i+2}: {a:.3f}' for i,a in enumerate(adj))+f'.  L1 vs L12: {ck[0,-1]:.3f}; L1 vs L6: {ck[0,5]:.3f}; L6 vs L12: {ck[5,-1]:.3f}. Full matrix in `geometry_results.json`, figure `cka.png`.\n')
md.append('## 5. Subject-mean offset removal\nDescriptive separation (no prediction): movement centroid distance / pooled within-class RMS radius, before vs after subtracting each subject\'s own mean.\n'+tab(['layer','raw','subject-centered'],[[str(l+1),f2(s['raw']),f2(s['subj_centered'])] for l,s in enumerate(Rp['sep'])]))
if Rp['loso']:
    md.append('\nLeave-one-subject-out predictive check (logistic regression, C=0.1, train-fit z-scoring; mean balanced accuracy over 12 held-out subjects +- SE across subjects; chance 0.5). Training subjects are each centered by their own mean in B-D.\n- A: no centering.\n- B: train subjects centered, test subject receives only a train-global-mean shift (permitted; uses no test data).\n- C: DIAGNOSTIC ONLY - test subject\'s own unlabeled windows used for its mean (needs unlabeled calibration data; not permitted unless granted).\n- D: DIAGNOSTIC ONLY - test mean from the subject\'s run 3 only (unlabeled calibration), scored on runs 7 and 11.\n'+
     tab(['layer','A','B (permitted)','C (diag.)','D (diag.)'],[[str(l+1)]+[f'{q[v][0]:.3f}+-{q[v][1]:.3f}' for v in 'ABCD'] for l,q in enumerate(Rp['loso'])]))
rkeys=[k for k in R if k.startswith('random')]
md.append('## 6. Random-weight comparison\nProvenance check: '+'; '.join(f'seed {k}: {v}' for k,v in prov.items() if k!='script')+f'.\nGeneration script: {prov["script"]}. This verifies consistency of the cached files with the script and metadata, not that the weights were random at run time.\n')
if rkeys:
    def m(k,f): return np.mean([[f(R[s],l) for l in range(NL)] for s in rkeys],0),np.array([f(Rp,l) for l in range(NL)])
    rows=[]
    for nm,f in (('eff. rank',lambda r,l:r['spec'][l]['erank_entropy']),('PC1 var',lambda r,l:r['spec'][l]['pc1']),('subject share',lambda r,l:r['var'][l]['subject']),('movement share',lambda r,l:r['var'][l]['movement']),('run share',lambda r,l:r['var'][l]['run']),('ctr DS-SM minus DS-DM cos',lambda r,l:r['cos'][l]['centered_DS_SM']-r['cos'][l]['centered_DS_DM'])):
        a,b=m(0,f); rows+= [[nm+' (pretrained)']+[f'{x:.3f}' for x in b],[nm+' (random mean)']+[f'{x:.3f}' for x in a]]
    if all(R[s]['loso'] for s in rkeys): 
        rows+=[['LOSO A (pretrained)']+[f'{q["A"][0]:.3f}' for q in Rp['loso']],['LOSO A (random mean)']+[f'{np.mean([R[s]["loso"][l]["A"][0] for s in rkeys]):.3f}' for l in range(NL)]]
    md.append(tab(['metric']+[f'L{l}' for l in L],rows))
    ckr=np.mean([R[s]['cka'] for s in rkeys],0); md.append(f'Random-init adjacent CKA: '+', '.join(f'{ckr[i,i+1]:.3f}' for i in range(NL-1))+f'; L1 vs L12: {ckr[0,-1]:.3f} (pretrained {ck[0,-1]:.3f}). Random seeds: {rkeys}. Differences are between one released checkpoint and three random inits; with 3 seeds they are exploratory.\n')
else: md.append('No usable random-weight caches.\n')
md.append('## Limitations / skipped\n'+('\n'.join('- '+n for n in notes) if notes else '- No operation skipped.')+f'\n- Total runtime: {time.perf_counter()-T0:.1f} s (budget {BUDGET} s), threads limited to 2.\n- Figures: `pca_by_layer.png`, `layerwise_metrics.png`, `spectra.png`, `cka.png`.\n')
(OUT/'report.md').write_text('\n'.join(md)); print('done',round(time.perf_counter()-T0,1),notes)
