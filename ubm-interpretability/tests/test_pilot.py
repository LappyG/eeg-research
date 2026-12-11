import json
from pathlib import Path

def test_smoke_observed_finite_and_layer_hooks():
    x=json.loads(Path('results/metrics/smoke_test.json').read_text())
    assert x['synthetic_only']
    assert x['runs']['cpu']['finite']
    assert len(x['runs']['cpu']['layer_shapes']) == 12
    assert x['runs']['cpu']['repeat_max_abs_diff'] < 1e-5
