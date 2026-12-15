"""Independent confirmation streams with restartable authoritative simulation.

The simulator and observation schedules are unchanged. A public namespace in
structure IDs changes every RNG stream and is recorded in the dataset config.
Workers write complete shards atomically; unfinished shards are regenerated.
"""
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
from pathlib import Path
import platform
import time
import numpy as np
from . import __version__
from .data import simulate_observation, source_fingerprint
from .physics import peaks, structure
from .protocol import SEED,SIZES,snapshot,observation_schedule,rng_seed,digest
from .io import save_npz,write_json,read_json,file_hash,manifest,load_targets,checked_load


def group_id(namespace,task,split,index):
    return f'{namespace}:{task}:{split}:{index:08d}'


def structure_theta(namespace,task,split,index,lower,upper):
    group=group_id(namespace,task,split,index)
    return np.random.default_rng(rng_seed(SEED,group,'theta')).uniform(lower,upper)


def _generate_block(args):
    root,cfg,split,start,stop,shard=args
    root=Path(root);record_path=root/'generation_records'/split/f'{shard:05d}.json'
    if record_path.exists():
        record=read_json(record_path)
        for section in ('observation','target'):
            item=record[section]
            assert file_hash(root/item['root']/item['path'])==item['sha256']
        return record
    task=cfg['task']['task'];track=cfg['track'];namespace=cfg['structure_namespace']
    obs_rows=[];target_rows=[];started=time.perf_counter()
    for index in range(start,stop):
        group=group_id(namespace,task,split,index)
        theta=structure_theta(namespace,task,split,index,cfg['task']['lower'],cfg['task']['upper'])
        peak_data=peaks(task,theta)
        for condition,replica in observation_schedule(task,cfg['suite'],split,group):
            sample_id=f'{group}:{condition}:{replica}'
            obs=simulate_observation(task,theta,track,condition,rng_seed(SEED,sample_id),peak_data,cfg['conditions'][condition])
            identity=dict(ids=sample_id,group_ids=group,condition=condition)
            obs_rows.append(dict(**identity,**obs));target_rows.append(dict(**identity,theta=theta))
    obs={k:np.asarray([row[k] for row in obs_rows]) for k in obs_rows[0]}
    targets={k:np.asarray([row[k] for row in target_rows]) for k in target_rows[0]}
    groups=sorted(set(obs['group_ids'].tolist()))
    record=dict(split=split,start=start,stop=stop,wall_seconds=time.perf_counter()-started)
    for section,arrays,label_root in [('observation',obs,'public'),('target',targets,'private' if split=='test' else 'public')]:
        rel=f'{split}/{section}s-{shard:05d}.npz';path=root/label_root/rel
        temporary=path.with_suffix('.npz.tmp');save_npz(temporary,**arrays);temporary.replace(path)
        record[section]=dict(root=label_root,path=rel,rows=len(obs_rows),sha256=file_hash(path),group_ids=groups)
    temporary=record_path.with_suffix('.json.tmp');write_json(temporary,record);temporary.replace(record_path)
    return record


def generate_confirmation(output,task,track,namespace,workers=8,preset='main',structures_per_shard=32):
    if not namespace or ':' in namespace:
        raise ValueError('A nonempty, colon-free confirmation namespace is required')
    root=Path(output);public=root/'public';private=root/'private'
    cfg=snapshot(task,track,preset,'v0.1+v0.2')
    cfg.update(structure_namespace=namespace,
               rng_identity='namespace:task:split:index; protocol seed and observation schedule unchanged')
    root.mkdir(parents=True,exist_ok=True);public.mkdir(exist_ok=True);private.mkdir(exist_ok=True)
    config_path=root/'generation_config.json'
    if config_path.exists():assert read_json(config_path)==cfg,'Refuse conflicting generation resume'
    else:write_json(config_path,cfg)
    if (public/'manifest.json').exists():return manifest(public)
    cif=public/'prototype.cif'
    cif.write_text(structure(task,cfg['task']['reference']).to(fmt='cif'),encoding='utf-8')
    generator=dict(package=__version__,source_sha256=source_fingerprint(),python=platform.python_version(),
        implementation='authoritative pymatgen/numpy simulator with namespaced independent streams',
        versions={name:importlib.metadata.version(name) for name in ('numpy','scipy','pymatgen','spglib','monty')})
    meta=dict(config=cfg,generator=generator,prototype=dict(path='prototype.cif',sha256=file_hash(cif),
        provenance='Fixed idealized protocol prototype'),splits={})
    test_targets=[]
    for split,size in zip(('train','val','test'),SIZES[preset]):
        tasks=[(str(root),cfg,split,start,min(start+structures_per_shard,size),i)
               for i,start in enumerate(range(0,size,structures_per_shard))]
        records=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # At most workers*2 unfinished blocks avoid unbounded IPC memory.
            for start in range(0,len(tasks),workers*2):
                records.extend(pool.map(_generate_block,tasks[start:start+workers*2]))
                if start%(workers*20)==0 or start+workers*2>=len(tasks):
                    print(dict(event='generate_confirmation',task=task,track=track,split=split,
                        structures=records[-1]['stop'],total=size),flush=True)
        def exported(record,section):return {k:v for k,v in record[section].items() if k!='root'}
        targets=[exported(r,'target') for r in records]
        meta['splits'][split]=dict(observations=[exported(r,'observation') for r in records],
            targets=[] if split=='test' else targets,structure_count=size,
            observation_count=sum(r['observation']['rows'] for r in records))
        if split=='test':test_targets=targets
    meta['dataset_id']=digest(meta)
    write_json(private/'manifest.json',dict(dataset_id=meta['dataset_id'],test_targets=test_targets))
    write_json(public/'manifest.json',meta)
    return meta


def audit_independence(main_public,pilot_public,main_private=None,pilot_private=None):
    """Actual stored coordinates, cross-split sets, and pilot prefix comparison."""
    main_meta,pilot_meta=manifest(main_public),manifest(pilot_public)
    result={};main_sets={};pilot_sets={};ids={}
    for name,public,private,sets in [('main',main_public,main_private,main_sets),('pilot',pilot_public,pilot_private,pilot_sets)]:
        for split in ('train','val','test'):
            labels=load_targets(public,split,private)
            unique={str(g):tuple(float(x) for x in theta) for g,theta in zip(labels['group_ids'],labels['theta'])}
            assert len(unique)==manifest(public)['splits'][split]['structure_count']
            sets[split]=set(unique.values());ids[name,split]=set(unique)
            assert len(sets[split])==len(unique),'Duplicate structure coordinates within split'
    for a in main_sets:
        for b in pilot_sets:
            overlap=main_sets[a]&pilot_sets[b]
            assert not overlap,(a,b,'lattice overlap')
            assert ids['main',a].isdisjoint(ids['pilot',b])
            result[f'main_{a}__pilot_{b}']=len(overlap)
        for b in main_sets:
            if a<b:assert not main_sets[a]&main_sets[b]
    actual=load_targets(main_public,'test',main_private)
    old=load_targets(pilot_public,'test',pilot_private)
    def ordered_theta(labels):
        unique={str(g):theta for g,theta in zip(labels['group_ids'],labels['theta'])}
        return np.stack([unique[g] for g in sorted(unique)])
    x,y=ordered_theta(actual),ordered_theta(old)
    shared_length=min(len(x),len(y))
    assert not np.any(np.all(x[:shared_length]==y[:shared_length],axis=1)),'Pilot test prefix reused'
    return dict(passed=True,main_dataset_id=main_meta['dataset_id'],pilot_dataset_id=pilot_meta['dataset_id'],
        overlaps=result,main_test_structures=len(x),pilot_test_structures=len(y),
        identical_test_prefix_rows=0,namespace=main_meta['config']['structure_namespace'])
