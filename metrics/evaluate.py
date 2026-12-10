"""One full-video MSE/PSNR and mean 2D framewise SSIM, using original pixels."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,tifffile
from quality_metrics import evaluate,SSIM_SETTINGS

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['clean','prediction','output']:p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError(str(a.output))
 h=hashlib.sha256()
 with tifffile.TiffFile(a.clean) as t:
  if t.series[0].dtype!=np.uint16:raise ValueError('Clean reference must be uint16')
  for frame in t.pages:h.update(np.ascontiguousarray(frame.asarray().astype('<u2',copy=False)).tobytes())
 result,ssims=evaluate(a.clean,a.prediction,h.hexdigest());result.update(clean=str(a.clean.resolve()),prediction=str(a.prediction.resolve()),ssim_settings=SSIM_SETTINGS)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));np.save(a.output.with_suffix('.frame_ssim.npy'),ssims);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
