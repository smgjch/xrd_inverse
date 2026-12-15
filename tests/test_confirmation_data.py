import numpy as np
import pytest
from xrdbench.confirmation_data import group_id,structure_theta
from xrdbench.protocol import task_spec,SEED,rng_seed


def test_confirmation_stream_is_disjoint_and_scaling_prefix_is_nested():
    cfg=task_spec('rutile');lo,hi=cfg['lower'],cfg['upper']
    namespace='main-confirmation-test'
    new=np.stack([structure_theta(namespace,'rutile','test',i,lo,hi) for i in range(512)])
    old=np.stack([np.random.default_rng(rng_seed(SEED,f'rutile:test:{i:08d}','theta')).uniform(lo,hi) for i in range(512)])
    assert not {tuple(x) for x in new}&{tuple(x) for x in old}
    assert not np.any(np.all(new==old,axis=1))
    prefix=np.stack([structure_theta(namespace,'rutile','train',i,lo,hi) for i in range(10)])
    larger=np.stack([structure_theta(namespace,'rutile','train',i,lo,hi) for i in range(25)])
    np.testing.assert_array_equal(prefix,larger[:10])
    assert ':train:' in group_id(namespace,'rutile','train',0)


def test_wrong_shard_structure_index_is_rejected(tmp_path):
    from xrdbench.io import save_npz,file_hash,checked_load
    path=tmp_path/'part.npz';save_npz(path,group_ids=np.array(['a','b']))
    record=dict(path=path.name,sha256=file_hash(path),group_ids=['a','wrong'])
    with pytest.raises(ValueError,match='structure index'):
        checked_load(tmp_path,record)
