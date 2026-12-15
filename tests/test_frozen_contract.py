from concurrent.futures import ThreadPoolExecutor
import pytest
from xrdbench.io import freeze_json,read_json


def test_parallel_workers_publish_one_complete_contract(tmp_path):
    path=tmp_path/'lock.json';obj=dict(particles=256,steps=10,scope='pilot')
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _:freeze_json(path,obj),range(24)))
    assert read_json(path)==obj
    with pytest.raises(ValueError,match='Conflicting'):
        freeze_json(path,dict(obj,steps=20))
    assert read_json(path)==obj
