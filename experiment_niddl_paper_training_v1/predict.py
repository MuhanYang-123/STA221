"""Native full-frame inference with the newly trained paper-protocol model."""
import argparse,json
from pathlib import Path
import numpy as np,tifffile,torch
from data import ROOT,fingerprint,atomic_json,stable_hash,hash_file
from paper_model import NIDDL2D
from train import load_checkpoint,model_hash,code_hashes,lock


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    source=fingerprint(a.input);archive=ROOT/'training/run_01/final_model.pt';saved=load_checkpoint(archive)
    if saved['epoch']!=100 or saved['config']['code_hashes']!=code_hashes():raise ValueError('Frozen model/code changed')
    if model_hash(saved['model'])!=saved['model_content_sha256']:raise ValueError('Model tensor identity changed')
    settings=dict(source=source,model_content_sha256=saved['model_content_sha256'],epoch=100,config_sha256=stable_hash(saved['config']),normalization='none; native float32 input/output; per-frame 2D; pad/crop only')
    a.output.parent.mkdir(parents=True,exist_ok=True);record=a.output.with_suffix('.json');partial=a.output.with_suffix('.partial.tif')
    with lock(a.output.with_suffix('.lock')):
        if record.exists():
            old=json.loads(record.read_text())
            if old['settings']!=settings or fingerprint(a.output)!=old['output']:raise ValueError('Existing prediction differs')
            print('Verified completed prediction; skipped.');return
        if a.output.exists():raise ValueError('Untracked final output; preserve it')
        if partial.exists():partial.unlink()
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=NIDDL2D().to(device);model.load_state_dict(saved['model']);model.eval()
        with tifffile.TiffFile(a.input) as f:
            shape=tuple(f.series[0].shape)
            if len(shape)!=3 or shape[1:]!=(250,250) or f.series[0].dtype!=np.uint16:raise ValueError('Expected native T,250,250 uint16 noisy movie')
            mapped=tifffile.memmap(partial,shape=shape,dtype='float32',bigtiff=True,photometric='minisblack',metadata={'axes':'TYX'})
            try:
                with torch.no_grad():
                    for start in range(0,shape[0],2):
                        batch=np.stack([f.pages[i].asarray() for i in range(start,min(start+2,shape[0]))]).astype(np.float32)
                        pred=model(torch.tensor(batch[:,None],device=device))[:,0].cpu().numpy()
                        if not np.isfinite(pred).all():raise ValueError('Nonfinite prediction')
                        mapped[start:start+len(pred)]=pred
                        if start%500==0:print('Prediction frames %d/%d'%(start+len(pred),shape[0]),flush=True)
                mapped.flush()
            finally:mapped._mmap.close()
        if fingerprint(a.input)!=source:raise ValueError('Noisy input changed')
        partial.replace(a.output);atomic_json(record,dict(settings=settings,output=fingerprint(a.output)))
        print('NIDDL PAPER-PROTOCOL PREDICTION COMPLETE: '+str(a.output),flush=True)

if __name__=='__main__':main()
