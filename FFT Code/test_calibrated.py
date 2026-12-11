"""Four calibrated-noise conditions, frozen FFT parameters, full annotated tests."""
import argparse
import concurrent.futures
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from calibrated_common import HERE,SCALE,GROUPS,METHODS,atomic_json
from fft_core import write_csv
from test_worker import run_video,verify_block_filter


def summarize():
    out=HERE/'results';rows=[];calibrations=[];audits=[]
    for group in GROUPS:
        folder=out/f"test_group_{group['group']}"
        records=[json.loads((folder/'checkpoints'/f'{i:03d}.json').read_text()) for i in range(1,81)]
        assert sum(r['n_frames'] for r in records)==409600
        assert sum(r['n_rois'] for r in records)==7420
        group_rows=[r for rec in records for r in rec['metrics']]
        write_csv(folder/'all_test_metrics.csv',group_rows)
        for rec in records:
            cal=rec['calibration'];assert abs(cal['snr_db']-group['target_snr_db'])<=.01
            calibrations.append(dict(video=rec['video'],**cal))
        rows.extend(group_rows)
        audits.extend([{k:v for k,v in rec.items() if k not in ['metrics','calibration']} for rec in records])
    assert len(rows)==1280 and len(calibrations)==320
    write_csv(out/'all_test_metrics_four_groups.csv',rows)
    atomic_json(out/'all_test_calibration_records.json',calibrations)
    atomic_json(out/'test_data_audit.json',audits)
    write_csv(out/'test_calibration_summary.csv',
        [{k:v for k,v in c.items() if k!='history'} for c in calibrations])
    keys=['mse','psnr_db','sampled_ssim','roi_rmse','roi_pearson','roi_peak_absolute_error',
          'biological_trace_pearson','clean_biological_trace_pearson','measured_input_snr_db','centered_input_snr_db']
    summary=[]
    for group in GROUPS:
        gid=group['group'];base={r['video']:r for r in rows if r['group']==gid and r['method']=='noisy'}
        for method in METHODS:
            subset=[r for r in rows if r['group']==gid and r['method']==method]
            s=dict(group=gid,target_snr_db=group['target_snr_db'],g=group['g'],sigma=group['sigma'],method=method,n_videos=80)
            for key in keys:
                values=[r[key] for r in subset]
                s[key+'_mean']=float(np.mean(values));s[key+'_sd']=float(np.std(values,ddof=1))
            s['videos_with_improved_roi_rmse']=sum(r['roi_rmse']<base[r['video']]['roi_rmse'] for r in subset)
            s['roi_rmse_reduction_percent']=float((1-s['roi_rmse_mean']/np.mean([r['roi_rmse'] for r in base.values()]))*100)
            summary.append(s)
    write_csv(out/'test_summary_four_groups.csv',summary)
    atomic_json(out/'test_completion.json',dict(base_videos=80,groups=4,total_condition_frames=1638400,
        roi_count_per_group=7420,metric_rows=len(rows),summary=summary,
        max_snr_error_db=max(abs(c['snr_db']-c['target_snr_db']) for c in calibrations)))
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    names={'noisy':'Noisy','temporal':'Temporal','spatial':'Spatial','spatiotemporal':'Spatiotemporal'}
    for ax,key in zip(axes,['psnr_db_mean','sampled_ssim_mean','roi_rmse_mean']):
        for method in METHODS:
            values=[next(r[key] for r in summary if r['group']==g['group'] and r['method']==method) for g in GROUPS]
            ax.plot([g['target_snr_db'] for g in GROUPS],values,'o-',label=names[method])
        ax.set(title=key,xlabel='Calibrated input SNR (dB)');ax.set_xticks([3,5,7,9]);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'test_metrics_by_snr.png',dpi=180);plt.close(fig)
    for group in GROUPS:
        gid=group['group'];folder=out/f'test_group_{gid}'
        with np.load(folder/'example_frames.npz') as sample:
            upper=float(np.percentile(sample['clean'],99.5))
            fig,axes=plt.subplots(1,5,figsize=(16,4))
            for ax,name in zip(axes,['clean',*METHODS]):
                ax.imshow(sample[name],cmap='gray',vmin=0,vmax=upper);ax.set_title(name);ax.axis('off')
            fig.suptitle(f'Test video 1, frame 201; calibrated {group["target_snr_db"]} dB input')
            fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)
        with np.load(folder/'traces/001.npz') as tr:
            fig,ax=plt.subplots(figsize=(12,4))
            for name in ['noisy','spatial','spatiotemporal','temporal','clean']:
                ax.plot(np.arange(600)*float(tr['dt']),tr[name][:600,0],label=name,
                        alpha=.45 if name in ['noisy','spatial'] else 1,linewidth=1)
            ax.set(title=f'Calibrated {group["target_snr_db"]} dB, test video 1, annotated ROI 1',xlabel='Time (s)',ylabel='Scaled intensity')
            ax.legend(ncol=5);fig.tight_layout();fig.savefig(folder/'traces_zoom.png',dpi=160);plt.close(fig)
    print('All calibrated tests summarized.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6)
    p.add_argument('--summarize-only',action='store_true');args=p.parse_args()
    if args.summarize_only:summarize();return
    out=HERE/'results'
    if not (out/'development_completion.json').exists():raise RuntimeError('Complete the development and validation run first')
    selected=json.loads((out/'selected_parameters.json').read_text())
    config=dict(groups=GROUPS,selected_parameters=selected,scale=SCALE,block=256,halo=32,
        calibration='Power SNR AFTER rounding/clipping, all 5120 frames; target tolerance .01dB',
        noise_seed='SeedSequence([22118,5,group,video,frame])',
        test_video_1='Reuse and reverify accepted demo residual/alpha when available',
        block_filter_check=verify_block_filter(),parameter_fitting='None in test stage')
    path=out/'test_config.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('Test configuration differs')
    atomic_json(path,config)
    tasks=[]
    # Interleave conditions, so all four noise levels progress concurrently.
    for i in range(1,81):
        for group in GROUPS:
            folder=out/f"test_group_{group['group']}"
            for sub in ['checkpoints','calibration','traces']:(folder/sub).mkdir(exist_ok=True,parents=True)
            if not (folder/'checkpoints'/f'{i:03d}.json').exists():
                tasks.append((i,str(HERE.parent/'test_data'),str(folder),SCALE,group,selected[str(group['group'])]))
    done=320-len(tasks);clock=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_video,t):t[4]['group'] for t in tasks}
        for future in concurrent.futures.as_completed(futures):
            i,seconds=future.result();done+=1
            print(f'Test {done}/320: group {futures[future]}, video {i}, {seconds:.1f}s; elapsed {time.monotonic()-clock:.0f}s',flush=True)
    summarize()


if __name__=='__main__':main()
