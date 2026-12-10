"""Full-video MSE/PSNR and mean framewise Wang-style grayscale SSIM.

SSIM matches skimage.metrics.structural_similarity with data_range=1,
gaussian_weights=True, sigma=1.5, use_sample_covariance=False, win_size=11.
Spatial Gaussian filters are applied with zero temporal sigma: no temporal SSIM.
"""
import hashlib
from pathlib import Path
from contextlib import contextmanager
import fcntl
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter

TARGETS=[9.,7.,5.,3.]
METHODS=['deepcad_self','deepcad_supervised','niddl_supervised']
LABELS=['DeepCAD self-supervised','DeepCAD supervised','NIDDL supervised']
COLORS=['#4C78A8','#F28E2B','#59A14F']
SSIM_SETTINGS=dict(data_range=1,gaussian_weights=True,sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,
                   aggregation='2D SSIM on each complete frame, valid interior excluding 5-pixel border; arithmetic mean across all frames',
                   implementation='scipy spatial Gaussian filters, truncate=3.5, reflect boundary, float64; no temporal filtering')


def spatial_ssim_batch(reference,prediction):
    x=np.asarray(reference,dtype=np.float64);y=np.asarray(prediction,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=3 or min(x.shape[1:])<11:raise ValueError('Expected matching T,H,W with H,W >=11')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite SSIM input')
    def blur(a):return gaussian_filter(a,sigma=(0,1.5,1.5),truncate=3.5,mode='reflect')
    ux=blur(x);uy=blur(y)
    vx=blur(x*x)-ux*ux;vy=blur(y*y)-uy*uy;vxy=blur(x*y)-ux*uy
    s=((2*ux*uy+.01**2)*(2*vxy+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))
    values=s[:,5:-5,5:-5].mean(axis=(1,2),dtype=np.float64)
    if not np.isfinite(values).all():raise ValueError('Undefined SSIM')
    return values


class Reader:
    def __init__(self,path,dtype):
        self.file=tifffile.TiffFile(path)
        try:
            self.shape=tuple(self.file.series[0].shape)
            if len(self.shape)!=3 or len(self.file.series)!=1 or len(self.file.pages)!=self.shape[0] or self.file.series[0].dtype!=np.dtype(dtype):
                raise ValueError('Unexpected grayscale TIFF '+str(path))
        except Exception:self.file.close();raise
    def block(self,start,n):return np.stack([self.file.pages[i].asarray() for i in range(start,start+n)])
    def __enter__(self):return self
    def __exit__(self,*args):self.file.close()


def evaluate(clean_path,prediction_path,expected_clean_hash):
    digest=hashlib.sha256();error_native=error_clipped=0.;below=above=0
    with Reader(clean_path,'uint16') as clean,Reader(prediction_path,'float32') as prediction:
        if clean.shape!=prediction.shape:raise ValueError('Clean and prediction shapes differ')
        nframes=clean.shape[0];pixels=int(np.prod(clean.shape));ssims=np.empty(nframes,dtype=np.float64)
        for start in range(0,nframes,16):
            count=min(16,nframes-start);raw=clean.block(start,count)
            digest.update(np.ascontiguousarray(raw.astype('<u2',copy=False)).tobytes())
            x=raw.astype(np.float64);y=prediction.block(start,count).astype(np.float64)
            if not np.isfinite(y).all():raise ValueError('Nonfinite prediction')
            error_native+=float(np.sum((y-x)**2,dtype=np.float64))
            xx=x/65535.;yy=np.clip(y/65535.,0,1)
            error_clipped+=float(np.sum((yy-xx)**2,dtype=np.float64))
            below+=int(np.count_nonzero(y<0));above+=int(np.count_nonzero(y>65535))
            ssims[start:start+count]=spatial_ssim_batch(xx,yy)
            if start==0 or start+count==nframes or start%1280==0:print('  MSE/PSNR/SSIM frames %d/%d'%(start+count,nframes),flush=True)
    if digest.hexdigest()!=expected_clean_hash:raise ValueError('Decoded clean pixels changed')
    mse=error_clipped/pixels;native=error_native/pixels
    result=dict(frames=nframes,pixels=pixels,mse_01_clipped=mse,mse_native=native,
                psnr_01_clipped_db=float(-10*np.log10(mse)) if mse>0 else None,
                psnr_01_unclipped_db=float(10*np.log10(65535.**2/native)) if native>0 else None,
                ssim_mean=float(ssims.mean(dtype=np.float64)),ssim_frame_std=float(ssims.std(ddof=1)) if nframes>1 else 0.,
                clipped_pixels=below+above,clipped_percent=100.*(below+above)/pixels,normalization_divisor=65535,data_range=1)
    return result,ssims


def compare_previous(actual,previous):
    for key in ['mse_01_clipped','mse_native']:
        if not np.isclose(actual[key],previous[key],rtol=1e-4,atol=1e-12 if key=='mse_01_clipped' else 1e-6):
            raise ValueError('Regenerated prediction differs from prior benchmark: '+key)
    for key in ['psnr_01_clipped_db','psnr_01_unclipped_db']:
        a,b=actual[key],previous[key]
        if (a is None)!=(b is None) or (a is not None and abs(a-b)>.001):
            raise ValueError('Regenerated PSNR differs from prior benchmark: '+key)


def atomic_npz(path,**values):
    partial=path.with_name(path.name+'.partial')
    with partial.open('wb') as f:np.savez_compressed(f,**values)
    partial.replace(path)
