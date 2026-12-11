from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.request
import yaml
cfg=yaml.safe_load(Path("configs/pilot.yaml").read_text())
root=Path('data/raw'); root.mkdir(parents=True,exist_ok=True)
def get(pair):
 subject,run=pair; name=f'S{subject:03d}R{run:02d}.edf'; target=root/name
 if not target.exists():
  tmp=target.with_suffix('.part')
  with urllib.request.urlopen(f'https://physionet.org/files/eegmmidb/1.0.0/S{subject:03d}/{name}',timeout=120) as response, tmp.open('wb') as out:
   import shutil; shutil.copyfileobj(response,out)
  tmp.replace(target)
 return name
jobs=[(s,r) for s in cfg["subjects"] for r in cfg["runs"]]
with ThreadPoolExecutor(max_workers=6) as pool:
 for f in as_completed([pool.submit(get,p) for p in jobs]): print(f.result(),flush=True)
