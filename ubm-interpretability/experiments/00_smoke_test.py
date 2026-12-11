"""Synthetic software validation only; never interpret as brain data."""
import json, os, platform, resource, subprocess, sys, time
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('MPLCONFIGDIR', str(Path('.mpl').resolve()))
import torch
from universal_brain import load_encoder

torch.manual_seed(42)
torch.set_grad_enabled(False)
checkpoint = Path('../universal-brain-base').resolve()
m = load_encoder(checkpoint, device='eeg', progress=False).eval()
for p in m.parameters(): p.requires_grad_(False)
layers = m.model.encoder.layers
assert len(layers)==12
x = torch.randn(1, 8, 1600)
pos = 0.08 * torch.randn(1, 8, 3)
result = {'synthetic_only':True,'python':sys.version,'platform':platform.platform(),'torch':torch.__version__, 'memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'])),'mps_available':torch.backends.mps.is_available(), 'cpu_fallback_enabled':os.environ['PYTORCH_ENABLE_MPS_FALLBACK'], 'checkpoint':str(checkpoint),'eeg_parameters':sum(p.numel() for p in m.parameters()),'layers':len(layers),'hidden_size':768,'input_shape':list(x.shape),'positions_shape':list(pos.shape),'runs':{}}
for device in ['cpu'] + (['mps'] if torch.backends.mps.is_available() else []):
    try:
        m.to(device)
        captured = {}
        handles = [layer.register_forward_hook(lambda mod, inp, out, key=key: captured.__setitem__(str(key), list((out[0] if isinstance(out,tuple) else out).shape))) for key,layer in layers.items()]
        outputs=[]; times=[]
        for i in range(2):
            start=time.perf_counter(); y=m(x,channel_positions=pos)
            if device=='mps': torch.mps.synchronize()
            times.append(time.perf_counter()-start); outputs.append(y.detach().cpu())
        for h in handles: h.remove()
        result['runs'][device]={'success':True,'latency_seconds':times,'output_shape':list(y.shape),'finite':bool(torch.isfinite(y).all()),'repeat_max_abs_diff':float((outputs[0]-outputs[1]).abs().max()),'layer_shapes':captured,'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'mps_driver_allocated_bytes':torch.mps.driver_allocated_memory() if device=='mps' else None}
        if device=='cpu': cpu_output=outputs[0]
        else: result['runs'][device]['cpu_max_abs_diff']=float((cpu_output-outputs[0]).abs().max())
    except Exception as e:
        result['runs'][device]={'success':False,'error':repr(e)}
        for h in locals().get('handles',[]): h.remove()
        m.to('cpu')
Path('results/metrics').mkdir(parents=True,exist_ok=True)
Path('results/metrics/smoke_test.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if not result['runs']['cpu']['success']: sys.exit(1)
