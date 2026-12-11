import sys
sys.path.insert(0,'src')
import numpy as np
import pytest
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from validation import permute_trials,validate_groups,logistic

def test_nested_subject_splits_disjoint():
 groups=np.repeat(np.arange(12),4); y=np.tile([0,1,0,1],12);x=np.zeros((len(y),1))
 for tr,te in LeaveOneGroupOut().split(x,y,groups):
  validate_groups(tr,te,groups)
  for a,b in GroupKFold(n_splits=3).split(x[tr],y[tr],groups[tr]): validate_groups(tr[a],tr[b],groups)
 with pytest.raises(ValueError):validate_groups(np.array([0]),np.array([1]),groups)

def test_scaler_fits_only_training_data():
 model=logistic(1);model.fit(np.array([[0],[1],[2],[3]]),np.array([0,0,1,1]))
 model.predict(np.array([[10000]]))
 assert model[0].mean_[0]==1.5

def test_permutation_is_deterministic_within_recording_and_preserves_sequence():
 y=np.tile([0,1,1,0,1,0],4);sub=np.repeat([1,1,2,2],6);runs=np.repeat([3,7,3,7],6)
 a=permute_trials(y,sub,runs,np.random.default_rng(10));b=permute_trials(y,sub,runs,np.random.default_rng(10));assert np.array_equal(a,b)
 for s in (1,2):
  for r in (3,7):
   ix=np.flatnonzero((sub==s)&(runs==r));before=y[ix];after=a[ix]
   assert sorted(before)==sorted(after)
   assert any(np.array_equal(after,np.roll(before,k)) for k in range(len(ix)))

def test_training_scaler_ignores_held_out_subject():
 from strict_scaling import fit_training_scaler
 x=np.array([[[0.,1.,2.,3.]],[[10000.,20000.,30000.,40000.]]]);subjects=np.array([1,2])
 a,b=fit_training_scaler(x,subjects,[1]);x[1]*=1000;c,d=fit_training_scaler(x,subjects,[1]);np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)

def test_strict_scaler_metadata_rejects_subject_mismatch(tmp_path,monkeypatch):
 from strict_validation import training_features
 monkeypatch.chdir(tmp_path)
 root=tmp_path/'feature';root.mkdir();stat=tmp_path/'results/strict_features/scalers';stat.mkdir(parents=True)
 np.save(root/'1-2.npy',np.zeros((2,12,3),dtype=np.float32))
 np.savez(stat/'1-2.npz',training_subjects=[1,3])
 with pytest.raises(ValueError,match='do not match'):training_features(root,np.array([1,2]),np.array([0,1]))

def test_cached_trials_are_nonoverlapping_and_unique():
 from pathlib import Path
 for file in Path('results/activations').glob('S*R*.npz'):
  data=np.load(file);starts=data['starts'];assert len(starts)==len(data['labels'])
  assert np.all(np.diff(starts)>=4.0)

def test_strict_nested_uses_fold_specific_cache(tmp_path,monkeypatch):
 from strict_validation import strict_nested,key
 monkeypatch.chdir(tmp_path)
 root=tmp_path/'features';root.mkdir();scalers=tmp_path/'results/strict_features/scalers';scalers.mkdir(parents=True)
 groups=np.repeat(np.arange(1,5),4);y=np.tile([0,0,1,1],4);rng=np.random.default_rng(2);features=rng.normal(size=(16,12,3)).astype('float32')
 needed=set()
 for tr,te in LeaveOneGroupOut().split(features,y,groups):
  needed.add(tuple(sorted(set(groups[tr]))))
  for a,b in GroupKFold(3).split(features[tr],y[tr],groups[tr]):needed.add(tuple(sorted(set(groups[tr[a]]))))
 for group in needed:
  k=key(group);np.save(root/(k+'.npy'),features);np.savez(scalers/(k+'.npz'),training_subjects=group)
 preds,selected,choices=strict_nested(root,y,groups,cs=(1.,),jobs=1)
 assert preds.shape==(16,12) and selected.shape==(16,) and len(choices)==4

def test_random_cache_alignment_for_every_recording():
 from pathlib import Path
 originals=sorted(Path('results/activations').glob('S*R*.npz'))
 if not originals:pytest.skip('Research data not downloaded')
 for seed in (11,22,33):
  files=sorted((Path('results/activations_random')/str(seed)).glob('S*R*.npz'))
  if len(files)!=len(originals):pytest.skip('Random feature cache not complete')
  for a,b in zip(originals,files):
   assert a.name==b.name
   with np.load(a) as x,np.load(b) as z:
    for k in ('labels','subject','run','starts'):np.testing.assert_array_equal(x[k],z[k])
