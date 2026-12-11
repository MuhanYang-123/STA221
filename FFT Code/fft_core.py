"""Shared FFT low-pass operators and metrics.
Gaussian frequency responses are filter shapes, not assumptions of Gaussian-only input noise.
Arrays use (time, y, x); this module does not fit parameters or run experiments.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import fft, ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_video(path):
    with Image.open(path) as im:
        return np.stack([np.asarray(im.seek(i) or im, dtype=np.float32)
                         for i in range(im.n_frames)])


def filter_axis(a, bandwidth, axis):
    # Reflection approximates nonperiodic boundaries. Pad at least four
    # standard deviations of the equivalent spatial/time Gaussian kernel.
    if bandwidth is None:
        return a
    pad = min(a.shape[axis]-1, max(8, int(np.ceil(4/(2*np.pi*bandwidth)))))
    widths = [(0, 0)] * a.ndim
    widths[axis] = (pad, pad)
    padded = np.pad(a, widths, mode='reflect')
    n = padded.shape[axis]
    freq = fft.rfftfreq(n)
    shape = [1]*a.ndim
    shape[axis] = len(freq)
    response = np.exp(-0.5*(freq/bandwidth)**2).astype(np.float32).reshape(shape)
    spectrum = fft.rfft(padded, axis=axis, workers=1)
    spectrum *= response
    result = fft.irfft(spectrum, n=n, axis=axis, workers=1)
    take = [slice(None)]*a.ndim
    take[axis] = slice(pad, -pad)
    return result[tuple(take)].copy()


def spatial_filter(a, bandwidth):
    return filter_axis(filter_axis(a, bandwidth, 1), bandwidth, 2)


def mse(a, b):
    # Accumulate by frame to avoid a full-size float64 temporary.
    return float(np.mean([np.mean((x-y)**2, dtype=np.float64) for x,y in zip(a,b)]))


def sampled_ssim(a, b, frames):
    # Local Gaussian SSIM, sigma 1.5, 11x11 window, population covariance,
    # fixed data_range=1; exclude the five-pixel image boundary.
    vals=[]
    for k in frames:
        x,y=a[k],b[k]
        gf=lambda z: ndimage.gaussian_filter(z,1.5,truncate=3.5,mode='reflect')
        ux,uy=gf(x),gf(y)
        vx=np.maximum(gf(x*x)-ux*ux,0)
        vy=np.maximum(gf(y*y)-uy*uy,0)
        cov=gf(x*y)-ux*uy
        s=((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))
        vals.append(float(s[5:-5,5:-5].mean()))
    return float(np.mean(vals))


def roi_masks(clean):
    # Proxy evaluation regions, NOT ground-truth cell segmentation.
    mean=clean.mean(axis=0)
    smooth=ndimage.gaussian_filter(mean,1)
    peaks=(smooth==ndimage.maximum_filter(smooth,size=19))
    peaks[:8]=False;peaks[-8:]=False;peaks[:,:8]=False;peaks[:,-8:]=False
    coords=np.argwhere(peaks)
    coords=sorted(coords,key=lambda p:smooth[tuple(p)],reverse=True)[:8]
    yy,xx=np.indices(mean.shape)
    return [((yy-y)**2+(xx-x)**2<=3**2) for y,x in coords], coords


def traces(a,masks):
    return np.stack([a[:,m].mean(axis=1) for m in masks])


def measure(clean, estimate, masks, frames):
    error=mse(clean,estimate)
    ct,et=traces(clean,masks),traces(estimate,masks)
    cors=[]
    for c,e in zip(ct,et):
        if c.std()>1e-8 and e.std()>1e-8:
            cors.append(float(np.corrcoef(c,e)[0,1]))
    return dict(mse=error,psnr_db=float(-10*np.log10(max(error,1e-20))),
                sampled_ssim=sampled_ssim(clean,estimate,frames),
                roi_pearson=float(np.mean(cors)) if cors else None,
                roi_rmse=float(np.sqrt(np.mean((ct-et)**2))),
                roi_peak_absolute_error=float(np.mean(np.abs(ct.max(axis=1)-et.max(axis=1)))))


def write_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


