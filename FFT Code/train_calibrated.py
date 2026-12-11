"""Empirical parameter fitting after per-video post-quantization SNR calibration.

240 development videos: all frames, all pixels, 14 candidates per noise group.
60 validation videos: frozen parameters only. No test videos enter this script.
"""
import argparse
import concurrent.futures
import json
import time
import numpy as np
from calibrated_common import HERE,SCALE,GROUPS,METHODS,atomic_json,load_raw,base_noise,quantize,calibrate,candidate_estimates,selected_estimate
from fft_core import filter_axis,spatial_filter,measure,roi_masks,write_csv


def process(task):
    video,stage,selected=task;start=time.monotonic()
    folder=HERE/'results'/f'{stage}_checkpoints'
    raw=load_raw(HERE.parent/'data/tif_file'/f'Train_video_75um_{video}.tif')
    assert raw.shape==(600,250,250)
    clean=raw.astype(np.float32)/SCALE;masks,_=roi_masks(clean)
    frames=np.linspace(0,599,20,dtype=int)
    rows=[];calibrations=[]
    for group in GROUPS:
        residual=base_noise(raw,video,group,domain=6)
        fit=calibrate(raw,residual,group);calibrations.append(fit)
        noisy=quantize(raw,residual,fit['alpha']).astype(np.float32)/SCALE
        del residual
        def consume(method,bt,bs,a):
            rows.append(dict(video=video,split=stage,group=group['group'],method=method,bt=bt,bs=bs,
                alpha=fit['alpha'],target_snr_db=group['target_snr_db'],measured_input_snr_db=fit['snr_db'],
                **measure(clean,a,masks,frames)))
        consume('noisy',None,None,noisy)
        if stage=='development':
            for method,bt,bs,a in candidate_estimates(noisy,filter_axis,spatial_filter):consume(method,bt,bs,a)
        else:
            for method in METHODS[1:]:
                p=selected[str(group['group'])][method]
                a=selected_estimate(noisy,p,filter_axis,spatial_filter)
                consume(method,p['bt'],p['bs'],a)
    atomic_json(folder/f'{video:03d}.json',dict(video=video,stage=stage,calibrations=calibrations,rows=rows,seconds=time.monotonic()-start))
    return video,time.monotonic()-start


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    out=HERE/'results';split=json.loads((HERE/'original_split.json').read_text())
    config=dict(noise_model='Y=clip(rint(X+alpha*(g*Poisson(X/g)-X+Normal(0,sigma^2))),0,65535)',
        groups=GROUPS,scale=SCALE,snr_definition='10log10(mean(X^2)/mean((Y-X)^2)), no mean subtraction',
        tolerance_db=.01,calibration='each entire video, after rounding and clipping',rounding='numpy.rint: nearest, ties to even',
        selection='Mean empirical image MSE, all 600 frames and all 250x250 pixels; development only',
        development_ids=split['development_ids'],validation_ids=split['validation_ids'],
        temporal_candidates=[.03,.06,.12,.24],spatial_candidates=[.16,.32],
        noise_seed='SeedSequence([22118,6,group,video,frame])')
    cfg=out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:raise ValueError('Existing configuration differs')
    atomic_json(cfg,config)
    for stage,ids in [('development',split['development_ids']),('validation',split['validation_ids'])]:
        folder=out/f'{stage}_checkpoints';folder.mkdir(exist_ok=True)
        selected=None if stage=='development' else json.loads((out/'selected_parameters.json').read_text())
        pending=[i for i in ids if not (folder/f'{i:03d}.json').exists()]
        done=len(ids)-len(pending);clock=time.monotonic()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in concurrent.futures.as_completed([pool.submit(process,(i,stage,selected)) for i in pending]):
                i,seconds=future.result();done+=1
                print(f'{stage} {done}/{len(ids)}: video {i}, {seconds:.1f}s; stage elapsed {time.monotonic()-clock:.0f}s',flush=True)
        if stage=='development':
            rows=[r for i in ids for r in json.loads((folder/f'{i:03d}.json').read_text())['rows']]
            assert len(rows)==14400
            write_csv(out/'development_all_candidates.csv',rows)
            selected={}
            for group in GROUPS:
                selected[str(group['group'])]={}
                for method in METHODS[1:]:
                    subset=[r for r in rows if r['group']==group['group'] and r['method']==method]
                    options=sorted({(r['bt'],r['bs']) for r in subset},key=str)
                    best=min(options,key=lambda q:np.mean([r['mse'] for r in subset if (r['bt'],r['bs'])==q]))
                    selected[str(group['group'])][method]=dict(bt=best[0],bs=best[1],
                        development_mse=float(np.mean([r['mse'] for r in subset if (r['bt'],r['bs'])==best])))
            atomic_json(out/'selected_parameters.json',selected)
            atomic_json(out/'parameter_fit_completion.json',dict(development_videos=240,test_used=False,selected_parameters=selected))
            print('FROZEN PARAMETERS '+json.dumps(selected),flush=True)
    selected=json.loads((out/'selected_parameters.json').read_text())
    rows=[];calibrations=[]
    for stage,ids in [('development',split['development_ids']),('validation',split['validation_ids'])]:
        for i in ids:
            record=json.loads((out/f'{stage}_checkpoints'/f'{i:03d}.json').read_text())
            calibrations.extend([dict(video=i,split=stage,**c) for c in record['calibrations']])
            for r in record['rows']:
                p=selected[str(r['group'])].get(r['method'])
                if r['method']=='noisy' or (r['bt']==p['bt'] and r['bs']==p['bs']):rows.append(r)
    assert len(rows)==4800 and len(calibrations)==1200
    write_csv(out/'all_300_selected_metrics.csv',rows)
    atomic_json(out/'all_300_calibration_records.json',calibrations)
    summary=[]
    for gid in range(1,5):
        for stage in ['development','validation','all300']:
            for method in METHODS:
                subset=[r for r in rows if r['group']==gid and r['method']==method and (stage=='all300' or r['split']==stage)]
                s=dict(group=gid,split=stage,method=method,n_videos=len(subset))
                for key in ['mse','psnr_db','sampled_ssim','roi_rmse','roi_pearson','roi_peak_absolute_error','measured_input_snr_db']:
                    values=[r[key] for r in subset if r[key] is not None]
                    s[key+'_mean']=float(np.mean(values));s[key+'_sd']=float(np.std(values,ddof=1))
                summary.append(s)
    write_csv(out/'development_summary.csv',summary)
    atomic_json(out/'development_completion.json',dict(videos=300,groups=4,metric_rows=len(rows),summary=summary))
    print('All 300 videos complete; calibrated-input validation finished.',flush=True)


if __name__=='__main__':main()
