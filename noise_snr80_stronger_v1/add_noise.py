"""Same 80 videos at SNR 9,7,5,3 dB: 320 calibrated noisy TIFFs.

Standalone noise-only version of the previous Poisson+Gaussian calibration.
Requires numpy and tifffile. No PyTorch/GPU, training or inference.
By default keep original frames; optionally --start-frame 100 --frames 5000
selects original one-based frames 101..5100 BEFORE generating noise.
Native uint16 output; does not normalize pixel values or change clean inputs.
SNR = 10 log10(sum(clean^2)/sum((saved_noisy-clean)^2)), all selected frames.
Every saved TIFF is read back and must be within 0.01 dB of its target.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import mmap
from pathlib import Path
import re

import numpy as np
import tifffile

FRAME_START=0
FRAME_COUNT=None
INPUT_PATHS=set()


def fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)

def atomic_json(path, value):
    partial = path.with_name(path.name + '.partial')
    partial.write_text(json.dumps(value, indent=2, allow_nan=False))
    partial.replace(path)

@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield

def release_pages(mapped):
    try:
        mapped._mmap.madvise(mmap.MADV_DONTNEED)
    except (AttributeError, OSError, ValueError):
        pass

class Reader:
    def __init__(self, path, dtype=None):
        self.path = Path(path)
        self.tif = tifffile.TiffFile(self.path)
        self.shape = tuple(self.tif.series[0].shape)
        self.dtype = self.tif.series[0].dtype
        if (len(self.shape) != 3 or len(self.tif.series) != 1
                or len(self.tif.pages) != self.shape[0]
                or tuple(self.tif.pages[0].shape) != self.shape[1:]):
            self.close()
            raise ValueError('Expected grayscale TYX TIFF, one frame per page: %s' % path)
        if dtype is not None and self.dtype != np.dtype(dtype):
            self.close()
            raise ValueError('Unexpected dtype: %s' % path)
        self.offset = FRAME_START if str(self.path.resolve()) in INPUT_PATHS else 0
        selected = FRAME_COUNT if str(self.path.resolve()) in INPUT_PATHS else None
        count = self.shape[0]-self.offset if selected is None else selected
        if self.offset < 0 or count < 1 or self.offset+count > self.shape[0]:
            self.close()
            raise ValueError("Requested frame range is outside input: %s" % path)
        self.shape = (count, *self.shape[1:])
        self.mapped = None
        try:
            self.mapped = tifffile.memmap(self.path, mode='r')
        except (ValueError, OSError):
            pass

    def block(self, start, count):
        start += self.offset
        if self.mapped is not None:
            result = self.mapped[start:start+count].copy()
            release_pages(self.mapped)
            return result
        return np.stack([self.tif.pages[n].asarray() for n in range(start, start+count)])

    def close(self):
        if getattr(self, 'mapped', None) is not None:
            self.mapped._mmap.close()
        if getattr(self, 'tif', None) is not None:
            self.tif.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

TARGETS = [9.,7.,5.,3.]
BASE_LEVELS = [(120.,480.),(160.,600.),(200.,720.),(240.,840.)]
TOLERANCE_DB = .01
SEED = 20261117


def pair_statistics(source,output):
    signal = error = 0.
    digest = hashlib.sha256()
    with Reader(source,'uint16') as clean, Reader(output,'uint16') as noisy:
        if clean.shape!=noisy.shape:
            raise ValueError('Noise output shape differs from source')
        for start in range(0,clean.shape[0],32):
            n = min(32,clean.shape[0]-start)
            raw = clean.block(start,n)
            digest.update(np.ascontiguousarray(raw.astype('<u2',copy=False)).tobytes())
            x = raw.astype(np.float64)
            delta = noisy.block(start,n).astype(np.float64)-x
            signal += float(np.sum(x*x,dtype=np.float64))
            error += float(np.sum(delta*delta,dtype=np.float64))
    if min(signal,error)<=0:
        raise ValueError('Undefined SNR for zero signal or zero noise')
    return dict(signal_sum_squares=signal,error_sum_squares=error,
                snr_db=float(10*np.log10(signal/error)),clean_pixels_sha256=digest.hexdigest())


def generate(source_record,video,group,folder):
    """Scalar rescale of one frozen residual, including saved clipping/rounding.

    Y = uint16(clip(round(X + a * [g*Poisson(X/g)-X + sigma*Z]),0,65535)).
    The residual is frozen while calibrating a; every group/video/frame has a
    distinct seed. Calibration observes the entire saved video, not a sample.
    """
    folder.mkdir(parents=True,exist_ok=True)
    output = folder/('video_%03d_noisy.tif'%video)
    cache = folder/('video_%03d_noise.json'%video)
    pending = folder/('video_%03d_noise.pending.json'%video)
    partial = folder/('video_%03d_noisy.partial.tif'%video)
    residual_path = folder/('video_%03d_residual.partial.npy'%video)
    source = Path(source_record['path'])
    if fingerprint(source)!=source_record['fingerprint']:
        raise ValueError('Clean source changed')
    gain,sigma = BASE_LEVELS[group-1]
    target = TARGETS[group-1]
    settings = dict(source=source_record,video=video,group=group,target_snr_db=target,
                    tolerance_db=TOLERANCE_DB,seed=SEED,base_gain=gain,base_sigma=sigma,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    algorithm='centered Poisson + Gaussian residual; scalar alpha calibrated AFTER uint16 round/clip')
    if cache.exists():
        saved = json.loads(cache.read_text())
        if (saved['settings']!=settings or saved['output']!=fingerprint(output)
                or abs(saved['statistics']['snr_db']-target)>TOLERANCE_DB):
            raise ValueError('Completed calibrated noise changed')
        print('Group %d video %d: verified saved SNR %.5f dB; skipped'%
              (group,video,saved['statistics']['snr_db']),flush=True)
        return saved
    state = json.loads(pending.read_text()) if pending.exists() else None
    if state is not None and state['settings']!=settings:
        raise ValueError('Partial noise belongs to other settings')
    if state is None:
        if any(p.exists() for p in (output,partial,residual_path)):
            raise ValueError('Untracked noise output exists; preserve it')
        state = dict(settings=settings,history=[])
        atomic_json(pending,state)
    if output.exists():
        statistics = pair_statistics(source,output)
        if (statistics['clean_pixels_sha256']!=source_record['clean_pixels_sha256']
                or abs(statistics['snr_db']-target)>TOLERANCE_DB):
            raise ValueError('Uncommitted calibrated noise fails verification')
    else:
        for path in (partial,residual_path):
            if path.exists():
                path.unlink()  # Owned uncommitted intermediates only.
        with Reader(source,'uint16') as clean:
            shape = clean.shape
            residual = np.lib.format.open_memmap(residual_path,mode='w+',dtype='float32',shape=shape)
            signal = residual_power = 0.
            digest = hashlib.sha256()
            try:
                for start in range(0,shape[0],32):
                    n = min(32,shape[0]-start)
                    original = clean.block(start,n)
                    digest.update(np.ascontiguousarray(original.astype('<u2',copy=False)).tobytes())
                    for offset,raw in enumerate(original):
                        frame = start+offset
                        x = raw.astype(np.float64)
                        rng = np.random.default_rng(np.random.SeedSequence([SEED,group,video,frame]))
                        e = (gain*rng.poisson(x/gain)-x+rng.normal(0.,sigma,x.shape)).astype(np.float32)
                        residual[frame] = e
                        signal += float(np.sum(x*x,dtype=np.float64))
                        residual_power += float(np.sum(e.astype(np.float64)**2,dtype=np.float64))
                    residual.flush(); release_pages(residual)
                if digest.hexdigest()!=source_record['clean_pixels_sha256']:
                    raise ValueError('Clean pixels differ from original 80-video source')
                if min(signal,residual_power)<=0:
                    raise ValueError('Source/residual has zero energy')
                desired_error = signal/10**(target/10)
                alpha = float(np.sqrt(desired_error/residual_power))
                low,high = 0.,None
                history = []
                for iteration in range(1,17):
                    mapped = tifffile.memmap(partial,shape=shape,dtype='uint16',bigtiff=True,
                                            photometric='minisblack',metadata={'axes':'TYX'})
                    error = 0.
                    try:
                        for start in range(0,shape[0],32):
                            n = min(32,shape[0]-start)
                            x = clean.block(start,n).astype(np.float64)
                            e = residual[start:start+n].copy().astype(np.float64)
                            release_pages(residual)
                            y = np.clip(np.rint(x+alpha*e),0,65535).astype(np.uint16)
                            mapped[start:start+n] = y
                            delta = y.astype(np.float64)-x
                            error += float(np.sum(delta*delta,dtype=np.float64))
                            mapped.flush(); release_pages(mapped)
                    finally:
                        mapped._mmap.close()
                    actual = float(10*np.log10(signal/error)) if error>0 else None
                    history.append(dict(iteration=iteration,alpha=alpha,actual_snr_db=actual))
                    state = dict(settings=settings,alpha=alpha,history=history)
                    atomic_json(pending,state)
                    print('Group %d video %d calibration %d: target %.2f, saved SNR %s dB'%
                          (group,video,iteration,target,actual),flush=True)
                    if actual is not None and abs(actual-target)<=TOLERANCE_DB:
                        break
                    if error<desired_error:
                        low = alpha
                    else:
                        high = alpha
                    proposed = alpha*np.sqrt(desired_error/error) if error>0 else alpha*2
                    if proposed<=low or (high is not None and proposed>=high):
                        proposed = (low+high)/2 if high is not None else max(alpha*2,low*2)
                    alpha = float(proposed)
                else:
                    raise RuntimeError('Unable to achieve requested saved-video SNR within tolerance')
            finally:
                residual._mmap.close()
        if fingerprint(source)!=source_record['fingerprint']:
            raise ValueError('Clean source changed during calibration')
        # Independent read-back of the uint16 file is the acceptance criterion.
        statistics = pair_statistics(source,partial)
        if (statistics['clean_pixels_sha256']!=source_record['clean_pixels_sha256']
                or abs(statistics['snr_db']-target)>TOLERANCE_DB):
            raise ValueError('Saved noise read-back failed SNR verification')
        partial.replace(output)
    saved = dict(settings=settings,output=fingerprint(output),statistics=statistics,
                 alpha=state.get('alpha'),calibration_history=state['history'])
    atomic_json(cache,saved)
    for path in (pending,residual_path):
        if path.exists():
            path.unlink()
    return saved


def prepare_source(path,number,output):
    """Cache selected clean-pixel statistics once per source video."""
    folder=output/'.source_records';folder.mkdir(parents=True,exist_ok=True)
    record=folder/('video_%03d.json'%number)
    expected=dict(fingerprint=fingerprint(path),start_frame_0based=FRAME_START,frames=FRAME_COUNT,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with lock(record.with_suffix('.lock')):
        if record.exists():
            saved=json.loads(record.read_text())
            if saved['identity']!=expected:
                raise ValueError('Cached source selection differs; use a new output folder')
            return saved['source']
        digest=hashlib.sha256()
        with Reader(path,'uint16') as reader:
            shape=list(reader.shape)
            for start in range(0,shape[0],64):
                pixels=reader.block(start,min(64,shape[0]-start))
                digest.update(np.ascontiguousarray(pixels.astype('<u2',copy=False)).tobytes())
        if fingerprint(path)!=expected['fingerprint']:
            raise ValueError('Clean source changed while reading')
        source=dict(path=str(path.resolve()),fingerprint=expected['fingerprint'],shape=shape,
                    clean_pixels_sha256=digest.hexdigest(),
                    original_frame_range_1based=[FRAME_START+1,FRAME_START+shape[0]])
        atomic_json(record,dict(identity=expected,source=source))
        return source


def main():
    global FRAME_START,FRAME_COUNT,INPUT_PATHS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Folder containing original clean videos 1..80')
    parser.add_argument('--output',type=Path,required=True,help='New output folder; earlier experiments remain intact')
    parser.add_argument('--start-frame',type=int,default=0,help='Zero-based first frame (100 discards first 100)')
    parser.add_argument('--frames',type=int,default=None,help='Number of frames after start; default all remaining')
    parser.add_argument('--task-id',type=int,default=None,help='Optional 1..320: (group-1)*80 + video')
    args=parser.parse_args()
    if args.start_frame<0 or (args.frames is not None and args.frames<1):parser.error('Invalid frame selection')
    if args.task_id is not None and not 1<=args.task_id<=320:parser.error('--task-id must be 1..320')
    files={}
    for path in args.input.rglob('*'):
        if not path.is_file() or path.suffix.lower() not in ('.tif','.tiff'):continue
        match=re.search(r'_(\d+)$',path.stem)
        if not match or int(match[1]) in files:raise ValueError('Invalid/duplicate input video number: '+str(path))
        files[int(match[1])]=path
    if set(files)!=set(range(1,81)):raise ValueError('Expected exactly input video IDs 1..80')
    FRAME_START,FRAME_COUNT=args.start_frame,args.frames
    INPUT_PATHS={str(path.resolve()) for path in files.values()}
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    videos=[(args.task_id-1)%80+1] if args.task_id is not None else range(1,81)
    for number in videos:
        source=prepare_source(files[number],number,output)
        groups=[(args.task_id-1)//80+1] if args.task_id is not None else range(1,5)
        for group in groups:
            folder=output/('group_%d_snr_%gdB'%(group,TARGETS[group-1]))
            folder.mkdir(exist_ok=True)
            with lock(folder/('video_%03d.lock'%number)):
                saved=generate(source,number,group,folder)
            print('DONE group=%d video=%d frames=%d target=%.2f actual=%.5f dB'%
                  (group,number,source['shape'][0],TARGETS[group-1],saved['statistics']['snr_db']),flush=True)
    if args.task_id is None:
        atomic_json(output/'noise_complete.json',dict(videos_per_group=80,total_videos=320,
                    target_snrs_db=TARGETS,tolerance_db=TOLERANCE_DB,
                    start_frame_0based=FRAME_START,frames=FRAME_COUNT,
                    seed=SEED,normalization='none; native uint16',
                    formula='Y=uint16(clip(round(X+a*(g*Poisson(X/g)-X+Normal(0,sigma))),0,65535))'))
        print('ALL 80 x 4 NOISY VIDEOS COMPLETE: '+str(output),flush=True)


if __name__=='__main__':main()
