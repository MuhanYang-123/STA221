"""Independent synthetic calibration checks and accepted-demo seed equivalence."""
import json
import numpy as np
from PIL import Image
from calibrated_common import HERE,GROUPS,base_noise,calibrate,quantize,measure_noise,atomic_json


def main():
    rng=np.random.default_rng(86)
    raw=np.clip(rng.gamma(2,1200,(40,64,64)),0,65535).astype(np.uint16)
    results=[]
    for group in GROUPS:
        e=base_noise(raw,1,group,domain=6)
        fit=calibrate(raw,e,group)
        y=quantize(raw,e,fit['alpha'])
        assert np.array_equal(y,np.rint(y)) and y.min()>=0 and y.max()<=65535
        a=raw.astype(np.float64)
        independent=10*np.log10(np.sum(a*a)/np.sum((y-a)**2))
        assert abs(independent-group['target_snr_db'])<=.01
        assert abs(independent-fit['snr_db'])<1e-10
        results.append(dict(group=group['group'],independently_measured_snr_db=float(independent),
                            target_snr_db=group['target_snr_db'],alpha=fit['alpha']))
    path=HERE.parent/'test_data/tif_file/Train_video_75um_1.tif'
    with Image.open(path) as im:first=np.asarray(im,dtype=np.uint16).copy()[None]
    demo=HERE.parent/'加噪校准Demo/cache'
    matches=[]
    for group in GROUPS:
        existing=np.memmap(demo/f"noise_group{group['group']}_float32.dat",mode='r',dtype=np.float32,shape=(5120,250,250))
        regenerated=base_noise(first,1,group,domain=5)
        assert np.array_equal(existing[0],regenerated[0])
        matches.append(group['group'])
    atomic_json(HERE/'results/calibration_verification.json',dict(synthetic_checks=results,
        accepted_demo_first_frame_noise_exactly_matched_groups=matches,
        note='Calibration independently recomputed from final integer clipped arrays'))
    print('Four synthetic SNR checks passed; all four accepted-demo first-frame noise arrays reproduced exactly.')


if __name__=='__main__':main()
