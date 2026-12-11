"""LOSO subspace ablation on cached UBM activations. All subspaces/scalers are fit on training subjects of each fold only."""
import os,time,glob,json,hashlib,csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
os.environ['MPLCONFIGDIR']=os.path.abspath('.mpl')
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
T0=time.perf_counter(); OUT=Path('results/subspace_ablation'); OUT.mkdir(parents=True,exist_ok=True); BUDGET=60
def left(): return BUDGET-(time.perf_counter()-T0)
LAYERS=[0,4,11]; KS=[0,1,2,3,5,10,20,30]; NRAND=5; notes=[]
def load(d):
    Z=[np.load(f) for f in sorted(glob.glob(f'{d}/S*.npz'))]
    return (np.concatenate([z['features'] for z in Z]),np.concatenate([z['labels'] for z in Z]),np.concatenate([[int(z['subject'])]*len(z['labels']) for z in Z]))
F,y,sub=load('results/activations'); subs=np.unique(sub); N=len(y)
cell=sub*2+y; cells=np.unique(cell)
def bal(t,p): return 0.5*((p[t==1]==1).mean()+(p[t==0]==0).mean())
def sep(Z,lab):
    d=np.linalg.norm(Z[lab==1].mean(0)-Z[lab==0].mean(0)); w=np.sqrt(np.mean([((Z[lab==c]-Z[lab==c].mean(0))**2).sum(1).mean() for c in (0,1)])); return d/w
def ss_parts(Z):
    tot=((Z-Z.mean(0))**2).sum(); g=Z.mean(0)
    sm={s:Z[sub==s].mean(0) for s in subs}; subj=sum((sub==s).sum()*((sm[s]-g)**2).sum() for s in subs)
    mov=sum((cell==c).sum()*((Z[cell==c].mean(0)-sm[c//2])**2).sum() for c in cells); return tot,subj,mov
def proj(Z,V): return Z if V is None or V.shape[1]==0 else Z-(Z@V)@V.T
def run_set(X0,tag):
    res=[]  # rows: layer,method,k,rank,subject(held out),acc,sep_test,sep_pool,rem_tot,rem_subj,rem_mov
    rng=np.random.default_rng(0); Q=[np.linalg.qr(rng.standard_normal((768,30)))[0] for _ in range(NRAND)]
    for l in LAYERS:
        X=X0[:,l]
        for s in subs:
            tr=sub!=s; te=~tr; mu=X[tr].mean(0); Xc=X-mu; Xtr=Xc[tr]; ytr=y[tr]
            sc=Xtr.std(); _,_,Vt=np.linalg.svd(Xtr,full_matrices=False); Vp=Vt[:30].T
            cm=np.stack([Xtr[sub[tr]==u].mean(0) for u in np.unique(sub[tr])]); cm=cm-cm.mean(0)
            _,sv,Vt2=np.linalg.svd(cm,full_matrices=False); Vs=Vt2[:10].T
            tot0,subj0,mov0=ss_parts(Xc)
            def ev(V,method,k,rank):
                A=proj(Xtr,V)/sc; B=proj(Xc[te],V)/sc
                clf=LogisticRegression(C=0.1,max_iter=300).fit(A,ytr); acc=bal(y[te],clf.predict(B))
                Zall=proj(Xc,V); t,sj,mv=ss_parts(Zall)
                return [l+1,method,k,rank,int(s),acc,sep(proj(Xc[te],V),y[te]),sep(Zall,y),t/tot0,sj/subj0,mv/mov0]
            for k in KS:
                res.append(ev(Vp[:,:k],'pca',k,k))
                r=min(k,10); res.append(ev(Vs[:,:r],'subject_centroid',k,r))
                for q in Q: res.append(ev(q[:,:k],'random',k,k))
            if left()<8 and tag!='pretrained': notes.append(f'{tag}: truncated at layer {l+1} subject {s}'); return res
    return res
sets={'pretrained':F}
for seed in (11,22,33):
    R,yr,sr=load(f'results/activations_random/{seed}')
    if (yr==y).all() and (sr==sub).all() and R.shape==F.shape: sets[f'random{seed}']=R
allres={}
for nm,X0 in sets.items():
    if nm not in allres and nm!='pretrained' and left()<(17): notes.append(f'{nm} skipped (runtime)'); continue
    fp=OUT/f'per_fold_{nm}.csv'
    if fp.exists():
        rows=list(csv.reader(open(fp)))[1:]
        if len(rows)==len(LAYERS)*len(subs)*len(KS)*(2+NRAND):
            allres[nm]=[[int(r[0]),r[1],int(r[2]),int(r[3]),int(r[4])]+[float(v) for v in r[5:]] for r in rows]; print(nm,'reused complete cache'); continue
    t=time.perf_counter(); allres[nm]=run_set(X0,nm); print(nm,round(time.perf_counter()-t,1),'s; elapsed',round(time.perf_counter()-T0,1),flush=True)
# ---- step 8: random-weight CKA inspection (no inference) ----
def cka(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64);a=a-a.mean(0);b=b-b.mean(0)
    return float(np.linalg.norm(a.T@b)**2/(np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b)))
insp={'hash':{},'rel_diff_adjacent':{},'rel_diff_vs_L1':{},'cka_adjacent_f64':{},'cka_L1_L12_f64':{},'cross_seed_same_layer':{},'vs_pretrained_same_layer':{},'layer_stats':{}}
caches={'pretrained':F}; 
for nm,X0 in sets.items(): caches[nm]=X0
for nm,X0 in caches.items():
    insp['hash'][nm]=[hashlib.sha256(np.ascontiguousarray(X0[:,l]).tobytes()).hexdigest()[:16] for l in range(12)]
    insp['rel_diff_adjacent'][nm]=[float(np.linalg.norm(X0[:,l+1]-X0[:,l])/np.linalg.norm(X0[:,l])) for l in range(11)]
    insp['rel_diff_vs_L1'][nm]=[float(np.linalg.norm(X0[:,l]-X0[:,0])/np.linalg.norm(X0[:,0])) for l in range(12)]
    insp['cka_adjacent_f64'][nm]=[cka(X0[:,l],X0[:,l+1]) for l in range(11)]
    insp['cka_L1_L12_f64'][nm]=cka(X0[:,0],X0[:,11])
    insp['layer_stats'][nm]=[dict(mean_norm=float(np.linalg.norm(X0[:,l],axis=1).mean()),centered_norm=float(np.linalg.norm(X0[:,l]-X0[:,l].mean(0),axis=1).mean()),mean_vec_norm=float(np.linalg.norm(X0[:,l].mean(0)))) for l in range(12)]
    if nm!='pretrained':
        insp['vs_pretrained_same_layer'][nm]=[cka(X0[:,l],F[:,l]) for l in range(12)]
rn=[k for k in caches if k.startswith('random')]
for i,a in enumerate(rn):
    for b in rn[i+1:]: insp['cross_seed_same_layer'][f'{a}_vs_{b}']=[cka(caches[a][:,l],caches[b][:,l]) for l in range(12)]
allh=[(nm,l,h) for nm,hs in insp['hash'].items() for l,h in enumerate(hs)]
from collections import Counter
dups=[h for h,c in Counter(h for _,_,h in allh).items() if c>1]; insp['duplicate_tensor_hashes']=dups
# file-level: do random-file hashes equal pretrained files?
insp['file_sha_equal_to_pretrained']={s:sum(hashlib.sha256(open(f,'rb').read()).hexdigest()==hashlib.sha256(open(f.replace('activations/','activations_random/%d/'%int(s)),'rb').read()).hexdigest() for f in sorted(glob.glob('results/activations/S*.npz'))) for s in (11,22,33) if os.path.isdir(f'results/activations_random/{s}')}
json.dump(insp,open(OUT/'cka_inspection.json','w'),indent=1)
# ---- save raw + aggregate ----
hdr=['layer','method','k','rank','heldout_subject','balanced_acc','sep_test','sep_pooled','rem_total_var','rem_subject_var','rem_movement_var']
for nm,rows in allres.items():
    with open(OUT/f'per_fold_{nm}.csv','w',newline='') as f: w=csv.writer(f); w.writerow(hdr); w.writerows(rows)
def agg(rows):
    A=np.array([[r[0],{'pca':0,'subject_centroid':1,'random':2}[r[1]],r[2],r[3],r[4]]+r[5:] for r in rows],float); out={}
    for l in LAYERS:
        for m in range(3):
            for k in KS:
                S=A[(A[:,0]==l+1)&(A[:,1]==m)&(A[:,2]==k)]
                # average over random draws within subject first
                per=[S[S[:,4]==s][:,5:].mean(0) for s in subs]; per=np.array(per)
                draws=[S[S[:,4]==s][:,5] for s in subs]
                out[(l+1,m,k)]=dict(rank=float(S[0,3]),acc=per[:,0].mean(),se=per[:,0].std(ddof=1)/np.sqrt(len(subs)),sep_test=per[:,1].mean(),sep_pool=per[:,2].mean(),rem_tot=per[:,3].mean(),rem_subj=per[:,4].mean(),rem_mov=per[:,5].mean(),per_subject=per[:,0])
    return out
G={nm:agg(r) for nm,r in allres.items()}
MN=['pca','subject_centroid','random']; MC=['C0','C3','0.5']
if True:
    fig,ax=plt.subplots(1,3,figsize=(16,4.5),sharey=True); P=G['pretrained']
    for a,l in zip(ax,[1,5,12]):
        for m in range(3):
            kk=[k for k in KS]; xs=[P[(l,m,k)]['rank'] for k in kk]; a.errorbar(xs,[P[(l,m,k)]['acc'] for k in kk],[P[(l,m,k)]['se'] for k in kk],label=MN[m],c=['C0','C3','gray'][m],marker='o',capsize=2,alpha=.85)
        a.axhline(.5,ls=':',c='k'); a.set_title(f'pretrained layer {l}'); a.set_xlabel('removed dimensions (rank)'); a.set_xscale('symlog',linthresh=1)
    ax[0].set_ylabel('LOSO balanced accuracy (mean ± SE over 12 subjects)'); ax[0].legend(); fig.suptitle('Movement decoding vs removed dimensions (exploratory; training-only subspaces)'); fig.tight_layout(); fig.savefig(OUT/'decoding_vs_removed_dims.png',dpi=80); plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(16,4.5))
    for a,l in zip(ax,[1,5,12]):
        for m in range(3):
            xs=[P[(l,m,k)]['rank'] for k in KS]; a.plot(xs,[P[(l,m,k)]['rem_subj'] for k in KS],'-o',c=['C0','C3','gray'][m],label=MN[m]+' subject var'); a.plot(xs,[P[(l,m,k)]['rem_mov'] for k in KS],'--s',c=['C0','C3','gray'][m],label=MN[m]+' movement var')
        a.set_xscale('symlog',linthresh=1); a.set_title(f'layer {l}: remaining variance fraction'); a.set_xlabel('removed dimensions')
    ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT/'remaining_variance.png',dpi=80); plt.close(fig)
    rn2=[k for k in G if k!='pretrained']
    if rn2:
        fig,ax=plt.subplots(1,3,figsize=(16,4.5),sharey=True)
        for a,l in zip(ax,[1,5,12]):
            for nm in G:
                a.plot(KS,[G[nm][(l,0,k)]['acc'] for k in KS],'-o',label=nm,lw=2.5 if nm=='pretrained' else 1)
            a.axhline(.5,ls=':',c='k'); a.set_title(f'PCA removal, layer {l}'); a.set_xlabel('k removed PCs'); a.set_xscale('symlog',linthresh=1)
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'random_vs_pretrained_pca.png',dpi=80); plt.close(fig)
# ---- report ----
def tab(h,rows): return '| '+' | '.join(h)+' |\n|'+'---|'*len(h)+'\n'+'\n'.join('| '+' | '.join(r)+' |' for r in rows)+'\n'
md=['# Subspace ablation (exploratory)\n','Cached activations only. LOSO over 12 subjects. In every fold the train mean, global scalar scale, PCA basis, subject-centroid basis and random bases use only the 11 training subjects. Classifier: logistic regression C=0.1 on globally scaled (not per-feature z-scored, so subspace removal is not undone) data. Subject-centroid subspace = SVD of the 11 centered training-subject centroids, so its rank is at most 10; for k>10 it stays rank 10 (compare with rank-matched random). Random = rank-matched orthonormal random subspace, mean of 5 draws. Accuracy = mean balanced accuracy ± SE over held-out subjects. **The whole k sweep is shown; do not read the max over k as an unbiased estimate (k was not selected by an inner loop).** Chance = 0.5. Sep = movement centroid distance / pooled within-class RMS radius (test = held-out subject windows only; pooled = all 540 windows under the fold projection). Remaining variance = fraction of between-subject SS (subject) and within-subject movement SS (movement) left after projection, measured on all 540 windows.\n']
for nm in G:
    P=G[nm]; md.append(f'## {nm}\n')
    for l in (1,5,12):
        rows=[]
        for k in KS:
            a=P[(l,0,k)];b=P[(l,1,k)];c=P[(l,2,k)]
            rows.append([str(k),f'{a["acc"]:.3f}±{a["se"]:.3f}',f'{b["acc"]:.3f}±{b["se"]:.3f} (r={b["rank"]:.0f})',f'{c["acc"]:.3f}±{c["se"]:.3f}',f'{a["sep_test"]:.3f}',f'{b["sep_test"]:.3f}',f'{c["sep_test"]:.3f}',f'{a["rem_subj"]:.2f}/{a["rem_mov"]:.2f}',f'{b["rem_subj"]:.2f}/{b["rem_mov"]:.2f}',f'{c["rem_subj"]:.2f}/{c["rem_mov"]:.2f}'])
        md.append(f'### Layer {l}\n'+tab(['k','acc PCA','acc subj-centroid','acc random','sep PCA','sep centroid','sep random','rem subj/mov PCA','rem subj/mov centroid','rem subj/mov random'],rows))
    if nm=='pretrained':
        md.append('### Paired difference vs k=0 (per-subject, mean ± SE; exploratory, no multiplicity correction)\n')
        rows=[]
        for l in (1,5,12):
            for m in (0,1):
                for k in (1,3,10,30):
                    d=P[(l,m,k)]['per_subject']-P[(l,0,0)]['per_subject']; rows.append([str(l),MN[m],str(k),f'{d.mean():+.3f}±{d.std(ddof=1)/np.sqrt(12):.3f}',f'{(d>0).sum()}/12 subjects improved'])
        md.append(tab(['layer','method','k','Δacc vs k=0','subjects'],rows))
        md.append('### Per-subject balanced accuracy (held-out subject)\n')
        rows=[]
        for l in (1,5,12):
            for lab,(m,k) in {'k=0':(0,0),'PCA k=10':(0,10),'PCA k=30':(0,30),'centroid k=10 (r10)':(1,10),'random r=10':(2,10)}.items():
                rows.append([str(l),lab]+[f'{v:.2f}' for v in P[(l,m,k)]['per_subject']])
        md.append(tab(['layer','config']+[f'S{s}' for s in subs],rows))
# step 8
md.append('## CKA inspection of random-weight caches (no new inference)\n')
md.append(f'- Duplicate layer-tensor SHA-256 prefixes across all caches/layers: {len(insp["duplicate_tensor_hashes"])} (0 means every layer tensor is byte-distinct). File-level bytes identical to pretrained files: {insp["file_sha_equal_to_pretrained"]}.\n')
for nm in caches:
    md.append(f'**{nm}**: relative diff ||L(l+1)-L(l)||/||L(l)||: '+', '.join(f'{v:.4f}' for v in insp['rel_diff_adjacent'][nm])+f'\n\nfull-precision (float64) adjacent CKA: '+', '.join(f'{v:.10f}' for v in insp['cka_adjacent_f64'][nm])+f'\n\nL1-L12 CKA {insp["cka_L1_L12_f64"][nm]:.10f}; relative diff L12 vs L1 {insp["rel_diff_vs_L1"][nm][11]:.4f}; mean activation norm L1 {insp["layer_stats"][nm][0]["mean_norm"]:.2f}, L12 {insp["layer_stats"][nm][11]["mean_norm"]:.2f}; centered norm L1 {insp["layer_stats"][nm][0]["centered_norm"]:.2f}, L12 {insp["layer_stats"][nm][11]["centered_norm"]:.2f}; mean-vector norm L1 {insp["layer_stats"][nm][0]["mean_vec_norm"]:.2f}, L12 {insp["layer_stats"][nm][11]["mean_vec_norm"]:.2f}.\n')
for k,v in insp['cross_seed_same_layer'].items(): md.append(f'- cross-seed CKA {k} by layer: '+', '.join(f'{x:.4f}' for x in v)+'\n')
for k,v in insp['vs_pretrained_same_layer'].items(): md.append(f'- CKA {k} vs pretrained, same layer: '+', '.join(f'{x:.4f}' for x in v)+'\n')
md.append('## Runtime / limitations\n'+('\n'.join('- '+n for n in notes) if notes else '- Nothing skipped.')+f'\n- Total runtime {time.perf_counter()-T0:.1f}s (budget {BUDGET}s), 2 threads. Per-fold values: `per_fold_*.csv`; plots: `decoding_vs_removed_dims.png`, `remaining_variance.png`, `random_vs_pretrained_pca.png`.\n- 12 subjects, ~45 test windows each; SEs ≈ 0.02, so most differences are within noise. Single classifier/regularization (C=0.1), not tuned. Pooled sep/remaining-variance include the held-out subject windows (projection is still train-only). Exploratory; no causal or biological claims.\n')
(OUT/'report.md').write_text('\n'.join(md)); print('done',round(time.perf_counter()-T0,1),notes)
