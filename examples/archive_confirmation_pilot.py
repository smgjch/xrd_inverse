"""Verify completed Pilot artifacts and archive sanitized reproducibility records."""
import argparse
import ast
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from xrdbench.io import file_hash, load_npz, read_json, write_json, manifest
from xrdbench.api import make_context


def main():
    p=argparse.ArgumentParser();p.add_argument('--nas',required=True)
    p.add_argument('--job-record',required=True);a=p.parse_args()
    root=Path(a.nas)/'confirmation_20261204';source=Path(__file__).resolve().parents[1]
    archive=root/'pilot_reproducibility.tar.gz'
    if archive.exists():raise FileExistsError('Preserve previous compact archive before creating another')
    assert read_json(root/'pilot_scope_override.json')['scope']=='pilot_only'
    assert read_json(root/'pilot_report/complete.json')['complete']
    jobs=read_json(a.job_record)
    assert len(jobs['successful_jobs'])==6
    assert all(j['status'] in ('done','success') and j['pod_exit_statuses']==[0]
               for j in jobs['successful_jobs'])
    assert read_json(root/'pilot_p1_decision.json')['extra_corrected_runs_allowed']==0
    compatibility=read_json(root/'pilot_scoring_compatibility.json')
    for retained in compatibility['affected_retained_outputs']:
        assert file_hash(root/retained['path'])==retained['original_prediction_sha256']
    checks=[];checkpoint_hashes=set();prediction_count=0
    for task in ('rutile','zno'):
        for track in ('calibrated','blind'):
            context=make_context(manifest(Path(a.nas)/'benchmark_v0.2_pilot/data'/task/track/'v0.1+v0.2/public'))
            names=['mdn','nsf','cvae','p1']+(['joint_base','2d_base'] if track=='blind' else [])
            for name in names:
                full=root/'pilot_iid_full'/task/track/name
                assert read_json(full/'complete.json')['structures']==512
                for wrapper in ('native','fallback'):
                    assert read_json(full/wrapper/'submission_validation.json')['passed']
                    fm=read_json(full/wrapper/'metrics.json')
                    assert fm['metadata']['prediction_sha256']==file_hash(full/wrapper/'predictions.npz')
                f=load_npz(full/'native/predictions.npz')
                lookup={str(x):i for i,x in enumerate(f['ids'])}
                audit=root/'pilot_audit'/task/track/name
                assert read_json(audit/'complete.json')['rows']==1408
                comparison=None;view_diagnostic=None
                for mode in ('raw','svgd10','gd10','topk'):
                    for wrapper in ('native','fallback'):
                        d=audit/mode/wrapper;r=read_json(d/'metrics.json')
                        assert r['metadata']['prediction_sha256']==file_hash(d/'predictions.npz')
                        assert r['metadata']['iid']==(mode=='raw')
                        assert r['metadata']['forward_calls']==(0 if mode=='raw' else 2560)
                        checkpoint_hashes.add(r['metadata']['checkpoint_sha256'])
                        x=load_npz(d/'predictions.npz')
                        assert x['samples'].shape==(1408,256,2) and np.isfinite(x['samples']).all()
                        assert len(set(x['group_ids'].tolist()))==128
                        if mode=='raw' and wrapper=='native':
                            ix=np.array([lookup[str(v)] for v in x['ids']])
                            comparison=float(np.max(np.abs(f['samples'][ix]-x['samples'])))
                            # Batch32 and batch2 NPU kernels need not couple each
                            # draw identically. MDN categorical CDF boundaries can
                            # amplify tiny probability changes into rare draw jumps.
                            # Keep both boards' predictions; quantify score impact.
                            delta=(f['samples'][ix]-x['samples'])/(context.upper-context.lower)
                            bound=2*np.linalg.norm(delta,axis=-1).mean(1)
                            full_metrics=load_npz(full/'native/per_sample.npz')
                            small_metrics=load_npz(d/'per_sample.npz')
                            assert np.array_equal(full_metrics['ids'][ix],small_metrics['ids'])
                            es_delta=small_metrics['official_iid_es']-full_metrics['official_iid_es'][ix]
                            # Both independent-pair and V-ES are bounded by twice
                            # the mean paired displacement for any fixed truth.
                            assert np.all(np.abs(es_delta)<=bound+1e-10)
                            v2=np.char.startswith(x['condition'],'hard_')
                            view_diagnostic=dict(raw_full_batch_size=32,raw_particle_batch_size=2,
                                coordinate_abs_difference_prior_quantiles=np.quantile(np.abs(delta),[.5,.99,.999,1]).tolist(),
                                mean_v2_es_difference=float(es_delta[v2].mean()),
                                mean_v2_es_difference_bound=float(bound[v2].mean()),
                                mean_v2_coverage_difference_pp=float((small_metrics['coverage90']-full_metrics['coverage90'][ix])[v2].mean()),
                                bitwise_cross_view_identity_claim=False,score_displacement_bound_verified=True)
                        prediction_count+=1
                checks.append(dict(task=task,track=track,method=name,
                    full_structures=512,particle_structures=128,particle_observations=1408,
                    native_raw_max_cross_view_difference=comparison,cross_view_diagnostic=view_diagnostic))
            point_root=root/'pilot_point_audit'/task/track
            assert read_json(point_root/'complete.json')['cloud_is_posterior'] is False
            for mode in ('raw','gd10'):
                d=point_root/mode;metadata=read_json(d/'metrics.json')['metadata']
                assert metadata['prediction_sha256']==file_hash(d/'predictions.npz')
                x=load_npz(d/'predictions.npz')
                assert x['point'].shape==(1408,2) and 'samples' not in x
    assert len(checks)==20 and prediction_count==160
    output=root/'reproducibility';output.mkdir(exist_ok=True)
    write_json(output/'integrity_checks.json',dict(passed=True,methods=checks,
        iid_submission_validations=40,particle_prediction_files=prediction_count,
        distinct_generative_checkpoints=len(checkpoint_hashes)))
    write_json(output/'jobs.json',jobs)
    gates=[]
    for job in jobs['successful_jobs']:
        phase=job['phase'];name=job['name']
        log=root/'logs'/(name+'.log')
        matching=[line for line in log.read_text().splitlines() if line.startswith("{'event': 'B4_GATE_PASSED'")]
        assert len(matching)==1,(phase,'Missing unique hardware gate evidence')
        gate=ast.literal_eval(matching[0]);gate.update(phase=phase,sid=job['sid'],log_sha256=file_hash(log))
        gates.append(gate)
    write_json(output/'hardware_gates.json',gates)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
    snapshot=output/'source_snapshot.tar.gz'
    subprocess.run(['git','archive','--format=tar.gz','--output',str(snapshot),'HEAD'],cwd=source,check=True)
    archives={p.name:file_hash(p) for p in root.glob('pilot-*.tar.gz')}
    files={}
    for directory in ('pilot_runs','pilot_iid_full','pilot_audit','pilot_point_audit',
                      'pilot_validation','pilot_svgd_validation','pilot_point_validation',
                      'pilot_analysis','pilot_report'):
        for path in sorted((root/directory).rglob('*')):
            if path.is_file() and path.suffix in ('.json','.csv','.pdf','.md','.tex'):
                files[str(path.relative_to(root))]=file_hash(path)
    names=('plan.json','freeze_rules.json','joint_head_selection.json','pilot_scope_override.json',
           'pilot_method_lock.json','pilot_p1_decision.json','pilot_input_provenance.json',
           'pilot_training_complete.json','pilot_svgd_selection.json','pilot_scoring_compatibility.json')
    contract_paths=[root/name for name in names]+list(root.glob('pilot_audit_complete_*.json'))
    assert all(p.exists() for p in contract_paths)
    contracts={p.name:file_hash(p) for p in contract_paths}
    write_json(output/'artifact_hashes.json',dict(source_commit=commit,source_archives=archives,
        root_contracts=contracts,result_artifacts=files,
        prediction_hash_location='Every metrics.json metadata.prediction_sha256',
        weight_hash_location='metrics.json metadata.checkpoint_sha256; pilot_input_provenance.json; pilot_runs/*/*/*/complete.json'))
    (output/'README.md').write_text('''# Reproducing the Pilot-only follow-up

All main data/training/reference/scaling work was cancelled. This archive is a
single-seed exploratory Pilot study, with 512 structures on the iid board and
128 structures on the particle/reference board. It contains no main results
or seed standard deviations.

The original source archives are immutable. Training used pilot-b4-v6.tar.gz;
validation and initial test inference used pilot-timing-v9.tar.gz. Two interrupted
audit configurations resumed with pilot-score-resume-v20.tar.gz, changing only
score validation/resume handling: the frozen NSF adapter already allows 1e-6
float32 support roundoff. Original prediction values and model settings are
retained; no clipping occurs. See pilot_scoring_compatibility.json and jobs.json for
worker IDs and zero-exit evidence, and artifact_hashes.json for source hashes.
The final source commit supplies CPU analysis, report and archive programs.

Commands run from the source root (NAS points at the parent xrd_inverse NAS
directory; use --device npu:0 for Ascend and XRD_BENCH_ALLOW_910B4=1 for B4):

    python -m examples.smoke_confirmation_npu
    python -m examples.run_confirmation_pilot_train --nas "$NAS" --device npu:0
    python -m examples.calibrate_confirmation_svgd --nas "$NAS" --device npu:0
    python -m examples.audit_confirmation_pilot --nas "$NAS" --device npu:0 --tasks rutile --tracks calibrated
    # Repeat the audit for rutile/blind, zno/calibrated and zno/blind.
    python -m examples.summarize_confirmation_pilot --nas "$NAS"
    python -m examples.report_confirmation_pilot --nas "$NAS"
    python -m examples.archive_confirmation_pilot --nas "$NAS" --job-record "$NAS/confirmation_20261204/job_record.json"

Completed training and inference outputs are reused by the runners; partial
fits must not be overwritten. pilot_method_lock.json binds the validation-only
settings. The P1 stop rule permits zero additional corrected fits. Re-scoring
and reporting do not change predictions or locked model settings.

The compact archive includes contracts, scores, plots, checkpoint hashes and
per-observation metrics. Predictions and weights remain in their immutable NAS
locations and are linked by their hashes. Numerical posterior references remain
in ../physics128_posterior_20261202, including convergence diagnostics. Earlier
code/checkpoints remain in ../cvae_physics_20261204 and the named baseline runs.
Merlin credentials, signed log URLs and raw launch responses are excluded.

Raw posterior samples use the official independent-pair ES; correlated refined
particles use all-pair V-ES. Empty-mask fallback is Bayes-exact; visible zero
counts are a separately flagged heuristic. The 16 Holm comparisons are
exploratory. Bootstrap units are independent structure IDs, conditional on the
single set of trained weights. Latency excludes model loading and file I/O.
''')
    with tarfile.open(archive,'w:gz') as tf:
        paths=list(output.rglob('*'))+contract_paths
        worker_archives=[root/name for name in sorted({j['source_archive'] for j in jobs['successful_jobs']})]
        assert all(p.exists() for p in worker_archives)
        paths.extend(worker_archives)
        for directory in ('pilot_report','pilot_analysis','pilot_validation','pilot_svgd_validation',
                          'pilot_point_validation','pilot_runs','pilot_iid_full','pilot_audit','pilot_point_audit'):
            paths.extend((root/directory).rglob('*'))
        for path in sorted(set(paths)):
            if path.is_file() and (path.suffix in ('.json','.csv','.pdf','.md','.tex')
                                  or path.name=='per_sample.npz' or path==snapshot or path in worker_archives):
                tf.add(path,arcname=str(path.relative_to(root)))
    write_json(output/'archive_checksum.json',dict(file=archive.name,sha256=file_hash(archive)))
    print(dict(event='PILOT_ARCHIVE_VERIFIED',archive=str(archive),methods=len(checks),
               bytes=archive.stat().st_size),flush=True)


if __name__=='__main__':main()
