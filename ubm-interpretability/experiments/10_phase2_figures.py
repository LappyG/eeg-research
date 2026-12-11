import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('results/metrics/phase2');figroot=Path('results/figures/phase2');figroot.mkdir(parents=True,exist_ok=True)
n=json.loads((root/'nested.json').read_text());raw=np.load(root/'nested_raw.npz');baseline=json.loads((root/'baselines.json').read_text());nonlinear=json.loads((root/'nonlinear.json').read_text());csp=json.loads((root/'csp_lda.json').read_text());rng=np.random.default_rng(13)
def save(name):
 plt.tight_layout();plt.savefig(figroot/(name+'.png'),dpi=180);plt.savefig(figroot/(name+'.svg'));plt.close()
means=np.array(n['layer_mean']);ci=np.array(n['layer_ci']);plt.figure(figsize=(8,4));plt.errorbar(np.arange(1,13),means,yerr=np.array([means-ci[:,0],ci[:,1]-means]),fmt='o-',capsize=3);plt.axhline(.5,color='gray',ls='--');plt.xlabel('Transformer layer');plt.ylabel('Mean subject balanced accuracy');plt.title('LOSO layerwise accuracy; subject bootstrap 95% CI');save('layerwise')
plt.figure(figsize=(7,4));null=raw['null_selected']
if len(null):plt.hist(null,bins=min(15,max(5,len(null)//4)),label='Circular-shift null');plt.axvline(n['selected_mean'],color='darkred',label='Observed');plt.legend()
else:plt.text(.5,.5,'Permutation test pending',ha='center')
plt.xlabel('Nested-selection mean subject balanced accuracy');plt.ylabel('Permutations');plt.title('Conditional null: within-recording label shifts');save('permutation')
labels=['Majority','Spectral','CSP–LDA','Random 11','Random 22','Random 33','Pretrained'];vals=[baseline['majority']['mean'],baseline['spectral']['mean'],csp['mean']]+[baseline[f'random_{s}']['mean'] for s in (11,22,33)]+[baseline['pretrained']['mean']];plt.figure(figsize=(8,4));plt.bar(labels,vals,color=['#9ba4b0']*3+['#95b2a1']*3+['#2c597d']);plt.axhline(.5,color='gray',ls='--');plt.ylim(0,1);plt.ylabel('Mean subject balanced accuracy');plt.xticks(rotation=25,ha='right');plt.title('Nested LOSO comparisons');save('baselines')
plt.figure(figsize=(9,4));plt.plot(n['subjects'],n['selected_subject_scores'],'o-',label='Pretrained');plt.plot(n['subjects'],baseline['spectral']['subject_scores'],'o-',label='Spectral');plt.plot(n['subjects'],csp['subject_scores'],'o-',label='CSP–LDA');plt.axhline(.5,color='gray',ls='--');plt.ylim(0,1);plt.xlabel('Held-out subject');plt.ylabel('Balanced accuracy');plt.title('Subject-level generalization');plt.legend();save('subjects')
t=json.loads((root/'temporal.json').read_text());names=['pre_cue_-2_to_0','cue_0_to_2','late_cue_2_to_4','post_cue_4_to_6'];plt.figure(figsize=(7,4));plt.plot([-1,1,3,5],[t[a]['mean'] for a in names],'o-');plt.axhline(.5,color='gray',ls='--');plt.ylim(0,1);plt.xlabel('Window midpoint relative to cue (s)');plt.ylabel('Mean subject balanced accuracy');plt.title('Cue-relative decoding (filter smearing possible)');save('temporal')
labels=['Linear','Quadratic','MLP'];v=[nonlinear[k]['mean'] for k in ['linear','quadratic','mlp']];plt.figure(figsize=(6,4));plt.bar(labels,v,color=['#2c597d','#659880','#d79561']);plt.axhline(.5,color='gray',ls='--');plt.ylim(0,1);plt.ylabel('Mean subject balanced accuracy');plt.title('Probes on inner-selected linear layers');save('nonlinear')
# Paired subject bootstrap; descriptive because LOSO training sets overlap.
pre=np.array(baseline['pretrained']['subject_scores']);samples=rng.integers(0,len(pre),(10000,len(pre)));comparisons={}
for name,other in [('spectral',baseline['spectral']['subject_scores']),('csp_lda',csp['subject_scores'])]+[(f'random_{s}',baseline[f'random_{s}']['subject_scores']) for s in (11,22,33)]:
 delta=pre-np.array(other);comparisons[name]={'mean_difference':float(delta.mean()),'subject_bootstrap_95_ci':np.percentile(delta[samples].mean(1),[2.5,97.5]).tolist()}
(root/'paired_bootstrap.json').write_text(json.dumps(comparisons,indent=2))
