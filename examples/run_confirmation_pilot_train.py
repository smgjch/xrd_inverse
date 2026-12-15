"""Six required pilot fits, val128 comparisons and a binding P1 stop rule."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from examples._flowing import task, Flow
from examples.evaluate_physics_exploration import data_v2, summarize_output
from xrdbench.api import make_context, make_batch, sample_seeds
from xrdbench.convnext import set_device, synchronize
from xrdbench.io import read_json, write_json, file_hash, manifest, load_npz
from xrdbench.metrics import cluster_ci
from xrdbench.physics_cvae import Adapter
from xrdbench.train_physics_cvae import train


def main():
    p=argparse.ArgumentParser();p.add_argument('--nas',required=True)
    p.add_argument('--device',default='npu:0');a=p.parse_args()
    nas=Path(a.nas);root=nas/'confirmation_20261204';old=nas/'cvae_physics_20261204'
    plan_path=Path(__file__).parents[1]/'docs/confirmation_plan.json'
    plan=read_json(plan_path);plan_hash=file_hash(plan_path)
    root.mkdir(exist_ok=True)
    frozen=root/'plan.json'
    if frozen.exists():assert read_json(frozen)==plan
    else:write_json(frozen,plan)
    torch.set_num_threads(4);os.environ['XRD_BENCH_DEVICE']=a.device

    @task
    def validate_inputs():
        records=[]
        for prototype in ('rutile','zno'):
            for track in ('calibrated','blind'):
                runs=old/'runs'/prototype/track
                selected=read_json(old/'evaluation'/prototype/track/'p1/selection.json')['selected_physics']
                assert selected in ('vi','feedback_vi')
                for name in ('base',selected):
                    done=read_json(runs/name/'complete.json')
                    assert done['epochs_completed']==30
                    assert file_hash(runs/name/'best.pt')==done['checkpoint_sha256']
                records.append(dict(task=prototype,track=track,selected=selected,
                    base_sha256=file_hash(runs/'base/best.pt'),
                    p1_sha256=file_hash(runs/selected/'best.pt')))
        write_json(root/'pilot_input_provenance.json',records)
        return records

    @task(depends_on=[validate_inputs])
    def matched_training(validate_inputs):
        outputs=[]
        for rec in validate_inputs:
            prototype,track=rec['task'],rec['track']
            public=nas/'benchmark_v0.2_pilot/data'/prototype/track/'v0.1+v0.2/public'
            initial=nas/'fair_startline_20261202/runs/cvae'/prototype/track/'seed0/best.pt'
            variants=([('2d_base',False,0.,False)] if track=='blind' else [])
            variants += [('p1_l64',rec['selected']=='feedback_vi',.01,None)]
            for variant,feedback,weight,joint in variants:
                output=root/'pilot_runs'/prototype/track/variant
                if output.exists() and not any(output.iterdir()):
                    output.rmdir()  # failed device initialization created no training artifacts
                if not (output/'complete.json').exists():
                    train(public,initial,output,device=a.device,feedback=feedback,weight=weight,
                          components=64 if weight else 16,joint=joint,
                          diagnostic_epochs=(1,15,30) if weight else (),max_seconds=1800)
                done=read_json(output/'complete.json')
                assert done['epochs_completed']==30 and done['weight']==weight
                assert done['joint']==(track=='blind' and joint is not False)
                outputs.append(str(output))
        assert len(outputs)==6
        write_json(root/'pilot_training_complete.json',dict(fits=outputs,corrected_p1_fits=4))
        return validate_inputs

    @task(depends_on=[matched_training])
    def val128_evaluation(matched_training):
        device=set_device(a.device);rows=[]
        for rec in matched_training:
            prototype,track=rec['task'],rec['track']
            public=nas/'benchmark_v0.2_pilot/data'/prototype/track/'v0.1+v0.2/public'
            context=make_context(manifest(public));arrays=data_v2(public,'val')
            paths={'base':old/'runs'/prototype/track/'base/best.pt',
                   'p1_l16':old/'runs'/prototype/track/rec['selected']/'best.pt',
                   'p1_l64':root/'pilot_runs'/prototype/track/'p1_l64/best.pt'}
            if track=='blind':paths['2d_base']=root/'pilot_runs'/prototype/track/'2d_base/best.pt'
            for name,path in paths.items():
                out=root/'pilot_validation'/prototype/track/name
                if not (out/'metrics.json').exists():
                    model=Adapter(context,path);samples=[]
                    for start in range(0,len(arrays['ids']),32):
                        batch=make_batch(arrays,slice(start,start+32))
                        samples.append(model.predict(batch,256,sample_seeds(batch,0))['samples'])
                    synchronize(device)
                    summarize_output(out,arrays,np.concatenate(samples),public,None,'val',
                        dict(stage='confirmation_pilot',method=name,iid=True,
                             checkpoint_sha256=file_hash(path),test_labels_read=False))
                rows.append(dict(task=prototype,track=track,method=name,path=str(out)))
        return rows

    @task(depends_on=[val128_evaluation])
    def stop_decision(val128_evaluation):
        pairs=[]
        for rec in val128_evaluation:
            if rec['method']=='base':continue
            left=load_npz(Path(rec['path'])/'per_sample.npz')
            right=load_npz(Path(rec['path']).parent/'base/per_sample.npz')
            assert np.array_equal(left['ids'],right['ids'])
            differences={key:cluster_ci(left[key]-right[key],left['group_ids'])
                         for key in ('official_iid_es','empirical_es','coverage90','mre_percent')}
            pairs.append(dict(**rec,against='base',differences=differences))
        wins=sum(p['differences']['official_iid_es']['ci95'][1]<0
                 for p in pairs if p['method']=='p1_l64')
        result=dict(pairs=pairs,corrected_wins=wins,freeze_p1_exploration=wins<3,
                    extra_corrected_runs_allowed=0,selection_split='val128',test_used=False)
        write_json(root/'pilot_p1_decision.json',result)
        print(dict(event='P1_STOP_DECISION',wins=wins,freeze=wins<3),flush=True)
        return result

    flow=Flow(stop_decision,max_workers=1,journal_path=str(root/f'pilot_train_flow_{plan_hash[:12]}.jsonl'))
    flow.run();print(flow.summary(),flush=True)
    assert (root/'pilot_p1_decision.json').exists(),'Pilot training/validation gate failed'


if __name__=='__main__':main()
