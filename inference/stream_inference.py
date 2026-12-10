"""Exact overlapping-tile inference with a rolling temporal accumulator."""
from pathlib import Path
import numpy as np
import tifffile
import torch
from common import Reader, release_pages


def starts(size, patch, stride):
    if size < patch or stride < 1 or stride > patch:
        raise ValueError('Invalid inference extent/stride')
    positions = list(range(0,size-patch+1,stride))
    if positions[-1] != size-patch:
        positions.append(size-patch)
    return positions


@torch.no_grad()
def predict_to_tiff(model, reader, output, patch, scale, device, amp):
    """Matches the earlier full-volume Hann blend without allocating a volume.

    Finalize frames before the next temporal tile starts: subsequent tiles
    cannot touch them. Peak working buffers are O(patch_T*H*W), not O(T*H*W).
    """
    shape = reader.shape
    patch = tuple(patch)
    stride = (max(1,patch[0]//2), max(1,3*patch[1]//4), max(1,3*patch[2]//4))
    positions = [starts(n,p,s) for n,p,s in zip(shape,patch,stride)]
    window = np.ones(patch,dtype=np.float32)
    for axis, length in enumerate(patch):
        weights = np.maximum(np.hanning(length),.1).astype(np.float32)
        broadcast = [1,1,1]; broadcast[axis] = length
        window *= weights.reshape(broadcast)
    accumulated = np.zeros((patch[0],*shape[1:]),dtype=np.float32)
    weights = np.zeros_like(accumulated)
    mapped = tifffile.memmap(output,shape=shape,dtype='float32',bigtiff=True,
                            photometric='minisblack',metadata={'axes':'TYX'})
    origin = 0
    count = 0
    total = int(np.prod([len(p) for p in positions]))

    def finalize(number):
        if np.any(weights[:number] <= 0):
            raise ValueError('Incomplete tile coverage')
        normalized = accumulated[:number]/weights[:number]
        if not np.isfinite(normalized).all():
            raise ValueError('Nonfinite blended prediction')
        mapped[origin:origin+number] = normalized
        mapped.flush()
        release_pages(mapped)

    try:
        model.eval()
        for temporal in positions[0]:
            if temporal > origin:
                delta = temporal-origin
                finalize(delta)
                remaining = patch[0]-delta
                accumulated[:remaining] = accumulated[delta:].copy()
                weights[:remaining] = weights[delta:].copy()
                accumulated[remaining:] = 0
                weights[remaining:] = 0
                origin = temporal
            block = reader.block(temporal,patch[0]).astype(np.float32)/scale
            for y in positions[1]:
                for x in positions[2]:
                    raw = np.ascontiguousarray(block[:,y:y+patch[1],x:x+patch[2]])
                    tensor = torch.from_numpy(raw[None,None]).to(device)
                    with torch.autocast(device_type=device.type,enabled=amp):
                        predicted = model(tensor)
                    predicted = predicted.float().cpu().numpy()[0,0]*scale
                    if predicted.shape != patch or not np.isfinite(predicted).all():
                        raise ValueError('Invalid prediction')
                    select = (slice(None),slice(y,y+patch[1]),slice(x,x+patch[2]))
                    accumulated[select] += predicted*window
                    weights[select] += window
                    count += 1
            if count == len(positions[1])*len(positions[2]) or count % 500 < len(positions[1])*len(positions[2]) or temporal == positions[0][-1]:
                print('  inference tiles %d/%d; frames finalized %d/%d' %
                      (count,total,origin,shape[0]),flush=True)
        finalize(shape[0]-origin)
    finally:
        mapped.flush()
        mapped._mmap.close()
    if count != total:
        raise ValueError('Incomplete inference')


def measure(clean_path, prediction_path, noisy_path, expected_clean_hash=None):
    """Unclipped, native-unit full-video reference metrics; float64 sums."""
    import hashlib
    digest = hashlib.sha256()
    signal = error = absolute = noisy_error = noisy_absolute = 0.
    with Reader(clean_path,'uint16') as clean, \
            Reader(prediction_path,'float32') as prediction, \
            Reader(noisy_path,'uint16') as noisy:
        if clean.shape != prediction.shape or clean.shape != noisy.shape:
            raise ValueError('Metric video shape mismatch')
        pixels = int(np.prod(clean.shape))
        for start in range(0,clean.shape[0],32):
            number = min(32,clean.shape[0]-start)
            original = clean.block(start,number)
            digest.update(np.ascontiguousarray(original.astype('<u2',copy=False)).tobytes())
            x = original.astype(np.float64)
            y = prediction.block(start,number).astype(np.float64)
            n = noisy.block(start,number).astype(np.float64)
            if not np.isfinite(y).all():
                raise ValueError('Nonfinite output')
            difference = y-x
            signal += float(np.sum(x*x,dtype=np.float64))
            error += float(np.sum(difference*difference,dtype=np.float64))
            absolute += float(np.sum(np.abs(difference),dtype=np.float64))
            noisy_error += float(np.sum((n-x)**2,dtype=np.float64))
            noisy_absolute += float(np.sum(np.abs(n-x),dtype=np.float64))
    if expected_clean_hash is not None and digest.hexdigest() != expected_clean_hash:
        raise ValueError('Decoded clean pixels differ from noise-generation source')
    if min(signal,error,noisy_error) <= 0:
        raise ValueError('Undefined SNR for zero signal/error')
    snr = float(10*np.log10(signal/error))
    input_snr = float(10*np.log10(signal/noisy_error))
    return dict(pixels=pixels,signal_sum_squares=signal,error_sum_squares=error,
                noisy_error_sum_squares=noisy_error,snr_db=snr,noisy_snr_db=input_snr,
                noisy_mae=noisy_absolute/pixels,
                delta_snr_db=snr-input_snr,mae=absolute/pixels,rmse=float(np.sqrt(error/pixels)),
                mse=error/pixels,psnr_db=float(10*np.log10(65535.**2/(error/pixels))),
                psnr_peak=65535,clean_pixels_sha256=digest.hexdigest())
