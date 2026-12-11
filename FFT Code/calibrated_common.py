"""Calibrated, rounded, clipped mixed noise, matching the accepted demo.

Raw X is uint16. E=g*Poisson(X/g)-X+Normal(0,sigma^2).
Y=clip(rint(X+alpha*E),0,65535). Alpha targets final power SNR on ALL frames.
No analytic independent zero-mean risk shortcut is used after calibration/clipping.
"""
from pathlib import Path
import json
import os
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
SCALE=22208.0
GROUPS=[dict(group=1,target_snr_db=9,g=120,sigma=480),
        dict(group=2,target_snr_db=7,g=160,sigma=600),
        dict(group=3,target_snr_db=5,g=200,sigma=720),
        dict(group=4,target_snr_db=3,g=240,sigma=840)]
METHODS=['noisy','temporal','spatial','spatiotemporal']
TEMPORAL=[.03,.06,.12,.24]
SPATIAL=[.16,.32]


def atomic_json(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def load_raw(path):
    with Image.open(path) as im:
        assert im.mode=='I;16' and im.size==(250,250),(path,im.mode,im.size)
        return np.stack([np.asarray(im.seek(k) or im,dtype=np.uint16).copy() for k in range(im.n_frames)])


def base_noise(raw,video,group,domain):
    e=np.empty(raw.shape,dtype=np.float32)
    for k in range(len(raw)):
        rng=np.random.default_rng(np.random.SeedSequence([22118,domain,group['group'],video,k]))
        a=raw[k].astype(np.float64)
        e[k]=(group['g']*rng.poisson(a/group['g'])-a+rng.normal(0,group['sigma'],a.shape)).astype(np.float32)
    return e


def quantize(raw,e,alpha):
    return np.clip(np.rint(raw.astype(np.float64)+alpha*e.astype(np.float64)),0,65535)


def measure_noise(raw,e,alpha,power=None):
    sse=0.;bias=0.;sumsq=0.;signal_sum=0.;low=0;high=0;pre_sse=0.
    for start in range(0,len(raw),64):
        a=raw[start:start+64].astype(np.float64);b=e[start:start+64].astype(np.float64)
        y=a+alpha*b
        low+=int(np.count_nonzero(y<0));high+=int(np.count_nonzero(y>65535))
        delta=np.clip(np.rint(y),0,65535)-a
        sse+=float(np.sum(delta*delta));bias+=float(np.sum(delta))
        pre_sse+=float(np.sum((alpha*b)**2))
        if power is None:sumsq+=float(np.sum(a*a))
        signal_sum+=float(np.sum(a))
    n=raw.size
    if power is None:power=sumsq/n
    variance=power-(signal_sum/n)**2
    return dict(snr_db=float(10*np.log10(power/(sse/n))),noise_mse_raw=sse/n,
        centered_snr_db=float(10*np.log10(variance/(sse/n))),
        snr_before_round_clip_db=float(10*np.log10(power/(pre_sse/n))),
        mean_error_raw=bias/n,low_clip_fraction=low/n,high_clip_fraction=high/n,
        signal_power_raw=power)


def calibrate(raw,e,group):
    power=sum(float(np.sum(a.astype(np.float64)**2)) for a in raw)/raw.size
    target_mse=power/10**(group['target_snr_db']/10)
    # Same representative sample as the accepted full-5120-frame demo.
    xs=np.asarray(raw[::4,::8,::8],dtype=np.float64)
    es=np.asarray(e[::4,::8,::8],dtype=np.float64)
    def loss(alpha):
        d=np.clip(np.rint(xs+alpha*es),0,65535)-xs
        return float(np.mean(d*d))
    lo=0.;hi=1.
    while loss(hi)<target_mse:hi*=2
    for _ in range(30):
        mid=(lo+hi)/2
        if loss(mid)<target_mse:lo=mid
        else:hi=mid
    alpha=(lo+hi)/2;history=[]
    for _ in range(12):
        measured=measure_noise(raw,e,alpha,power)
        history.append(dict(alpha=alpha,**measured))
        if abs(measured['snr_db']-group['target_snr_db'])<.005:break
        alpha*=(target_mse/measured['noise_mse_raw'])**(1/1.7)
    else:raise RuntimeError(('Calibration failed',group,history))
    assert abs(measured['snr_db']-group['target_snr_db'])<=.01
    return dict(group=group['group'],target_snr_db=group['target_snr_db'],g=group['g'],sigma=group['sigma'],
                alpha=alpha,n_frames=len(raw),history=history,**measured)


def candidate_estimates(noisy,filter_axis,spatial_filter):
    for bt in [None,*TEMPORAL]:
        temporal=filter_axis(noisy,bt,0)
        for bs in [None,*SPATIAL]:
            if bt is None and bs is None:continue
            method='spatial' if bt is None else ('temporal' if bs is None else 'spatiotemporal')
            yield method,bt,bs,spatial_filter(temporal,bs) if bs else temporal


def selected_estimate(noisy,p,filter_axis,spatial_filter):
    return spatial_filter(filter_axis(noisy,p['bt'],0),p['bs'])
