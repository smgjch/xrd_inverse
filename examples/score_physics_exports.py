"""Score the four selected raw P1 exports with the unchanged benchmark scorer."""
import argparse
from pathlib import Path
import time
from xrdbench.evaluate import score
from xrdbench.io import read_json

p=argparse.ArgumentParser();p.add_argument('--nas',required=True);p.add_argument('--wait-seconds',type=float,default=0);a=p.parse_args()
nas=Path(a.nas);root=nas/'cvae_physics_20261204'
deadline=time.monotonic()+a.wait_seconds
for task in ('rutile','zno'):
    for track in ('calibrated','blind'):
        data=nas/'benchmark_v0.2_pilot'/'data'/task/track/'v0.1+v0.2'
        dest=root/'official_p1_score'/task/track
        export=root/'official_p1'/task/track
        while not (export/'manifest.json').exists() and time.monotonic()<deadline:
            time.sleep(30)
        if not (dest/'metrics.json').exists():
            score(data/'public',export,dest,private=data/'private')
        r=read_json(dest/'metrics.json');assert r['validation']['passed']
        print(dict(task=task,track=track,passed=True,official_v2_es=r['by_domain']['v0.2']['energy_score']),flush=True)
