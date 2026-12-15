"""Locked pilot P3, nonempty OOD, reliability and rank audit predictions."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from xrdbench.api import make_context,make_batch,sample_seeds
from xrdbench.convnext import set_device
from xrdbench.io import read_json,write_json,file_hash,manifest,concatenate,iter_observations,save_npz,freeze_json,load_npz
from xrdbench.public_fallback import apply_public_fallback
from xrdbench.study_inference import adapter_for_spec,predict_modes,predict_point_physics
from xrdbench.study_metrics import score_output
from xrdbench.submission import SubmissionWriter,validate_submission


def pilot_specs(nas,root,task,track,include_joint,representative):
    old=nas/'cvae_physics_20261204'
    selected=read_json(old/'evaluation'/task/track/'p1/selection.json')['selected_physics']
    p1=(root/'pilot_runs'/task/track/'p1_l64/best.pt' if representative=='L64'
        else old/'runs'/task/track/selected/'best.pt')
    specs={name:dict(kind=name,checkpoint=str(nas/'fair_startline_20261202/runs'/name/task/track/'seed0/best.pt'))
           for name in ('mdn','cvae')}
    specs['nsf']=dict(kind='nsf',checkpoint=str(nas/'nsf_pilot_20261124/runs'/task/track/'seed0/best.pt'))
    specs['p1']=dict(kind='physics_cvae',checkpoint=str(p1))
    if track=='blind':
        # Archive both no-physics controls in Pilot even if one is not selected
        # for the compact main lineup.
        specs['joint_base']=dict(kind='physics_cvae',checkpoint=str(old/'runs'/task/track/'base/best.pt'))
        specs['2d_base']=dict(kind='physics_cvae',checkpoint=str(root/'pilot_runs'/task/track/'2d_base/best.pt'))
    return specs


def main():
    p=argparse.ArgumentParser();p.add_argument('--nas',required=True);p.add_argument('--device',default='npu:0')
    p.add_argument('--tasks',nargs='+',default=['rutile','zno']);p.add_argument('--tracks',nargs='+',default=['calibrated','blind'])
    a=p.parse_args();nas=Path(a.nas);root=nas/'confirmation_20261204'
    assert (root/'pilot_svgd_selection.json').exists(),'Validation calibration must finish before pilot test audit'
    selection=read_json(root/'pilot_svgd_selection.json');joint=read_json(root/'joint_head_selection.json')
    p1=read_json(root/'pilot_p1_decision.json')
    relative={name:np.mean([r['differences']['official_iid_es']['mean'] for r in p1['pairs'] if r['method']==name])
              for name in ('p1_l16','p1_l64')}
    representative='L64' if relative['p1_l64']<relative['p1_l16'] else 'L16'
    lock=dict(svgd_sha256=file_hash(root/'pilot_svgd_selection.json'),rules_sha256=file_hash(root/'freeze_rules.json'),
        joint_selection_sha256=file_hash(root/'joint_head_selection.json'),p1_decision_sha256=file_hash(root/'pilot_p1_decision.json'),
        p1_representative=representative,p1_val_delta_es=relative,hyperparameter_test_tuning_forbidden=True)
    lock_path=root/'pilot_method_lock.json'
    freeze_json(lock_path,lock)
    device=set_device(a.device);os.environ['XRD_BENCH_DEVICE']=a.device;torch.set_num_threads(4)
    conditions={'broad_ood','voigt_ood','drop30_ood','window26_30_stress','no_signal_stress'}
    for task in a.tasks:
        for track in a.tracks:
            data=nas/'benchmark_v0.2_pilot/data'/task/track/'v0.1+v0.2'
            public,private=data/'public',data/'private';meta=manifest(public);context=make_context(meta)
            full_arrays=concatenate(iter_observations(public,'test','full'))
            arrays=concatenate(iter_observations(public,'test','physics128'))
            sel=np.isin(arrays['condition'],list(conditions))|np.char.startswith(arrays['condition'],'hard_')
            arrays={k:v[sel] for k,v in arrays.items()}
            settings=next(s for s in selection if s['task']==task and s['track']==track)
            for name,spec in pilot_specs(nas,root,task,track,joint['include_joint'],representative).items():
                out=root/'pilot_audit'/task/track/name
                if (out/'complete.json').exists():continue
                adapter=adapter_for_spec(context,spec)
                # Full 512-structure iid board. Particle comparisons below use
                # the common physics128 set and retain a distinct score table.
                raw_root=root/'pilot_iid_full'/task/track/name
                if not (raw_root/'complete.json').exists():
                    retained=raw_root/'native/predictions.npz'
                    if retained.exists():
                        previous=load_npz(retained)
                        assert all(np.array_equal(previous[k],full_arrays[k]) for k in ('ids','group_ids','condition'))
                        raw=previous['samples'];assert raw.shape==(len(full_arrays['ids']),256,2)
                        write_json(raw_root/'resume_prediction_provenance.json',dict(
                            retained_prediction_sha256=file_hash(retained),checkpoint_sha256=file_hash(spec['checkpoint']),
                            method_lock_sha256=file_hash(lock_path),reason='reuse prediction bytes written before interrupted scoring'))
                    else:
                        raw=[]
                        for i in range(0,len(full_arrays['ids']),32):
                            b=make_batch(full_arrays,slice(i,i+32))
                            raw.append(adapter.predict(b,256,sample_seeds(b,0))['samples'])
                        raw=np.concatenate(raw)
                    batch_all=make_batch(full_arrays)
                    wrapped,reasons=apply_public_fallback(batch_all,raw,context,sample_seeds(batch_all,0))
                    for version,samples in [('native',raw),('fallback',wrapped)]:
                        dest=raw_root/version
                        info=dict(method=name,method_name=name+'_'+version,mode='raw',wrapper=version,iid=True,
                            checkpoint_sha256=file_hash(spec['checkpoint']),method_lock_sha256=file_hash(lock_path),
                            empty_mask_observations=int(reasons['empty_mask'].sum()),
                            zero_count_observations=int(reasons['observed_zero_counts'].sum()),zero_count_fallback_is_heuristic=True)
                        if not (dest/'metrics.json').exists():
                            score_output(dest,full_arrays,public,'test',info,samples=samples,private=private)
                        submission=dest/'submission'
                        if not (submission/'manifest.json').exists():
                            writer=SubmissionWriter(submission,meta,'test','posterior',info,view='full')
                            writer.add(full_arrays['ids'],dict(samples=samples))
                            writer.finish(dict(verified_by_runner=False,source='prediction export; no standalone timing claim'))
                        validation,_,_=validate_submission(public,submission)
                        assert validation['passed'],validation
                        write_json(dest/'submission_validation.json',validation)
                    write_json(raw_root/'complete.json',dict(completed=True,structures=len(set(full_arrays['group_ids'].tolist()))))
                outputs,cost=predict_modes(adapter,arrays,context,device,settings,batch_size=2)
                batch=make_batch(arrays);seeds=sample_seeds(batch,0)
                for mode,samples in outputs.items():
                    wrapped,reasons=apply_public_fallback(batch,samples,context,seeds)
                    for version,pred in [('native',samples),('fallback',wrapped)]:
                        dest=out/mode/version
                        if (dest/'metrics.json').exists():continue
                        score_output(dest,arrays,public,'test',dict(method=name,mode=mode,wrapper=version,
                            iid=mode=='raw',checkpoint_sha256=file_hash(spec['checkpoint']),
                            method_lock_sha256=file_hash(lock_path),forward_calls=0 if mode=='raw' else 2560,
                            **cost,empty_mask_observations=int(reasons['empty_mask'].sum()),
                            zero_count_observations=int(reasons['observed_zero_counts'].sum()),
                            zero_count_fallback_is_heuristic=True),samples=pred,private=private)
                write_json(out/'complete.json',dict(method=name,rows=len(arrays['ids']),modes=list(outputs),**cost))
            point_out=root/'pilot_point_audit'/task/track
            if not (point_out/'complete.json').exists():
                from xrdbench.convnext import Adapter as PointAdapter
                checkpoint=nas/'convnext_pilot_20261124/runs'/task/track/'seed0/best.pt'
                adapter=PointAdapter(context,checkpoint)
                points,cloud,cost=predict_point_physics(adapter,arrays,context,device,settings,batch_size=2)
                for mode,point in points.items():
                    if not (point_out/mode/'metrics.json').exists():
                        score_output(point_out/mode,arrays,public,'test',dict(method='ConvNeXt1D',mode=mode,
                            iid=False,checkpoint_sha256=file_hash(checkpoint),**cost,
                            forward_calls=0 if mode=='raw' else 2560),point=point,private=private)
                save_npz(point_out/'perturbation_cloud_diagnostic.npz',ids=arrays['ids'],
                    group_ids=arrays['group_ids'],condition=arrays['condition'],samples=cloud)
                write_json(point_out/'complete.json',dict(completed=True,cloud_is_posterior=False,**cost))
    write_json(root/f'pilot_audit_complete_{"_".join(a.tasks)}_{"_".join(a.tracks)}.json',dict(completed=True,method_lock=lock))


if __name__=='__main__':main()
