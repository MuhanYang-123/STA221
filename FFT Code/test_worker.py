"""Full-length calibrated, quantized mixed-noise test worker, called by test_mixed.py.
Uses provided cell masks and simulated activity references; no fitting here.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy import sparse
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent/'test_data_inspection/python_packages'))
import h5py
from fft_core import filter_axis,spatial_filter,sampled_ssim,write_csv
from calibrated_common import SCALE,GROUPS,atomic_json,load_raw,base_noise,quantize,calibrate,measure_noise

METHODS=['noisy','temporal','spatial','spatiotemporal']
HALO=32
BLOCK=256


def atomic_json(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)


def extract_traces(a,masks):
    # Gather only pixels belonging to the ROIs. Sparse.dot would cast the
    # entire float32 movie block to float64 for these float64 mask weights.
    # This computes the same weighted means without that dense conversion.
    pixels=a.reshape(len(a),-1)[:,masks.indices].astype(np.float64)
    pixels*=masks.data[None,:]
    return np.add.reduceat(pixels,masks.indptr[:-1],axis=1)


def correlations(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64)
    a-=a.mean(axis=0);b-=b.mean(axis=0)
    denom=np.sqrt(np.sum(a*a,axis=0)*np.sum(b*b,axis=0))
    good=denom>1e-15
    result=np.full(a.shape[1],np.nan)
    result[good]=np.sum(a[:,good]*b[:,good],axis=0)/denom[good]
    return result


def verify_block_filter():
    rng=np.random.default_rng(221)
    a=rng.normal(size=(600,5,5)).astype(np.float32)
    full=filter_axis(a,.03,0);parts=[]
    for start in range(0,600,BLOCK):
        end=min(start+BLOCK,600);lo=max(0,start-HALO);hi=min(600,end+HALO)
        part=filter_axis(a[lo:hi],.03,0)
        parts.append(part[start-lo:end-lo])
    error=float(np.max(np.abs(full-np.concatenate(parts))))
    # Finite reflection pads create tiny FFT-length dependent boundary tails.
    # Check on unit-variance random input; the operator check is independent of the observation noise scale.
    assert error<5e-5,error
    return error


def run_video(task):
    i,data,out,scale,group,parameters=task;
    sigma=group['sigma'];start_time=time.monotonic()
    data=Path(data);out=Path(out);stem=f'Train_video_75um_{i}'
    im=Image.open(data/'tif_file'/f'{stem}.tif')
    count=im.n_frames;shape=(im.height,im.width)
    if count!=5120 or shape!=(250,250):raise ValueError((i,count,shape))
    first=np.asarray(im,dtype=np.float32).copy()
    with h5py.File(data/'mat_file'/f'{stem}.mat') as f:
        export_max=float(f['noise_free_tif_max'][0,0])
        base=f['baseim'][()].T
        step=export_max/65535
        quant_error=float(np.max(np.abs(first*(export_max/65535)-base)))
        if quant_error>step*.55+1e-5:
            raise ValueError(f'Video {i}: first frame fails clean-export check: {quant_error}, step {step}')
        dt=float(f['spike_opts/dt'][0,0])
        ideal=f['ideal'][()]
    with h5py.File(data/'trace_gt'/f'{stem}.mat') as f:
        biological=f['trace_gt'][()]
        neuron_ids=f['neuron_id'][()].reshape(-1)
    with Image.open(data/'mask_gt'/f'{stem}.tif') as mask_file:
        masks=[]
        for k in range(mask_file.n_frames):
            mask_file.seek(k);mask=np.asarray(mask_file)>0
            if not np.array_equal(mask,ideal[k].T>0):
                raise ValueError(f'Video {i}, mask {k}: mask/component orientation mismatch')
            if not mask.any():raise ValueError(f'Empty mask {i}/{k}')
            masks.append(mask.copy())
    if biological.shape!=(count,len(masks)):raise ValueError((i,biological.shape,len(masks)))
    n_rois=len(masks)
    weights=sparse.csr_matrix(np.stack([m.reshape(-1).astype(np.float32)/m.sum() for m in masks]))
    del masks
    del ideal
    selected_frames=set(np.linspace(0,count-1,20,dtype=int).tolist())
    sums={m:0. for m in METHODS};ssims={m:[] for m in METHODS}
    all_traces={m:[] for m in ['clean',*METHODS]}
    raw=load_raw(data/'tif_file'/f'{stem}.tif')
    demo=HERE.parent/'加噪校准Demo'
    cached=demo/'cache'/f"noise_group{group['group']}_float32.dat"
    if i==1 and cached.exists() and (demo/'calibration.json').exists():
        cached_clean=np.memmap(demo/'cache/clean_uint16.dat',mode='r',dtype=np.uint16,shape=raw.shape)
        assert np.array_equal(raw,cached_clean),'Accepted demo cache belongs to different clean input'
        del cached_clean
        residual=np.memmap(cached,mode='r',dtype=np.float32,shape=raw.shape)
        old=json.loads((demo/'calibration.json').read_text())
        previous=next(r for r in old['groups'] if r['group']==group['group'])
        assert previous['g']==group['g'] and previous['sigma']==group['sigma'] and previous['target_snr_db']==group['target_snr_db']
        alpha=previous['alpha'];stats=measure_noise(raw,residual,alpha)
        assert abs(stats['snr_db']-group['target_snr_db'])<=.01
        fit=dict(group=group['group'],target_snr_db=group['target_snr_db'],g=group['g'],sigma=group['sigma'],alpha=alpha,n_frames=count,source='Accepted demo, reverified on full video',**stats)
    else:
        residual=base_noise(raw,i,group,domain=5)
        fit=calibrate(raw,residual,group)
    atomic_json(out/'calibration'/f'{i:03d}.json',fit)
    sample={};minimum=float('inf');maximum=0;signal_sum=0.;signal_square_sum=0.
    for start in range(0,count,BLOCK):
        end=min(count,start+BLOCK);lo=max(0,start-HALO);hi=min(count,end+HALO)
        clean=raw[lo:hi].astype(np.float32)/scale
        noisy=quantize(raw[lo:hi],residual[lo:hi],fit['alpha']).astype(np.float32)/scale
        temporal=filter_axis(noisy,parameters['temporal']['bt'],0)
        core=slice(start-lo,end-lo);reference=clean[core]
        minimum=min(minimum,float(reference.min()));maximum=max(maximum,float(reference.max()))
        signal_sum+=float(np.sum(reference,dtype=np.float64));signal_square_sum+=float(np.sum(reference.astype(np.float64)**2))
        all_traces['clean'].append(extract_traces(reference,weights))
        picks=[k-start for k in sorted(selected_frames) if start<=k<end]
        def consume(name,estimate):
            # Work framewise for a bounded memory footprint.
            sums[name]+=sum(float(np.sum((a-b)**2,dtype=np.float64)) for a,b in zip(reference,estimate))
            if picks:ssims[name].append((len(picks),sampled_ssim(reference,estimate,picks)))
            all_traces[name].append(extract_traces(estimate,weights))
            if start<=200<end:sample[name]=estimate[200-start].copy()
        consume('noisy',noisy[core]);consume('temporal',temporal[core])
        consume('spatial',spatial_filter(noisy[core],parameters['spatial']['bs']))
        joint_temporal=temporal if parameters['temporal']['bt']==parameters['spatiotemporal']['bt'] else filter_axis(noisy,parameters['spatiotemporal']['bt'],0)
        consume('spatiotemporal',spatial_filter(joint_temporal[core],parameters['spatiotemporal']['bs']))
        if start<=200<end:sample['clean']=reference[200-start].copy()
    im.close()
    all_traces={m:np.concatenate(parts) for m,parts in all_traces.items()}
    clean_traces=all_traces['clean']
    count_pixels=count*shape[0]*shape[1]
    power=signal_square_sum/count_pixels
    variance=power-(signal_sum/count_pixels)**2
    noise_mse=sums['noisy']/count_pixels
    input_snr=float(10*np.log10(power/noise_mse))
    centered_snr=float(10*np.log10(variance/noise_mse))
    rows=[]
    clean_bio_corr=correlations(clean_traces,biological)
    for method in METHODS:
        tr=all_traces[method]
        error=sums[method]/(count*shape[0]*shape[1])
        roi_corr=correlations(tr,clean_traces);bio_corr=correlations(tr,biological)
        rows.append(dict(video=i,group=group['group'],target_snr_db=group['target_snr_db'],alpha=fit['alpha'],method=method,n_frames=count,n_rois=n_rois,
            mse=error,psnr_db=float(-10*np.log10(max(error,1e-20))),
            sampled_ssim=sum(n*v for n,v in ssims[method])/sum(n for n,v in ssims[method]),
            measured_input_snr_db=input_snr,centered_input_snr_db=centered_snr,
            roi_rmse=float(np.sqrt(np.mean((tr-clean_traces)**2))),
            roi_pearson=float(np.nanmean(roi_corr)),
            roi_peak_absolute_error=float(np.mean(np.abs(tr.max(axis=0)-clean_traces.max(axis=0)))),
            biological_trace_pearson=float(np.nanmean(bio_corr)),
            clean_biological_trace_pearson=float(np.nanmean(clean_bio_corr))))
    np.savez_compressed(out/'traces'/f'{i:03d}.npz',
        **all_traces,biological_ground_truth=biological,neuron_ids=neuron_ids,dt=dt)
    if i==1:
        np.savez_compressed(out/'example_frames.npz',**sample)
    assert abs(input_snr-group['target_snr_db'])<=.01,(i,group,input_snr)
    result=dict(video=i,group=group['group'],calibration=fit,n_frames=count,shape=list(shape),n_rois=n_rois,dt=dt,
        clean_export_quantization_step=step,clean_export_first_frame_max_error=quant_error,
        first_frame_sha256=hashlib.sha256(first.astype(np.uint16).tobytes()).hexdigest(),
        scaled_min=minimum,scaled_max=maximum,seconds=time.monotonic()-start_time,metrics=rows)
    atomic_json(out/'checkpoints'/f'{i:03d}.json',result)
    return i,result['seconds']

