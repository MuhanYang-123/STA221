"""Evaluate final epoch on all held-out frame pairs; never selects the model."""
import json
import numpy as np,torch
from torch.nn import functional as F
from data import ROOT,load_pairs,stable_hash,atomic_json,write_csv
from paper_model import NIDDL2D
from train import load_checkpoint,model_hash,lock,code_hashes


def main():
    folder=ROOT/'training/run_01';done=json.loads((folder/'training_complete.json').read_text());saved=load_checkpoint(folder/'final_model.pt')
    if saved['epoch']!=100 or model_hash(saved['model'])!=done['model_content_sha256']:raise ValueError('Final model archive changed')
    manifest=json.loads((ROOT/'data_manifest.json').read_text())
    if saved['config']['data_manifest_sha256']!=stable_hash(manifest) or saved['config']['code_hashes']!=code_hashes():raise ValueError('Model/data/code mismatch')
    output=ROOT/'evaluation';output.mkdir(exist_ok=True)
    with lock(output/'.evaluation.lock'):
        marker=output/'evaluation_complete.json'
        if marker.exists():
            if json.loads(marker.read_text())['model_content_sha256']!=done['model_content_sha256']:raise ValueError('Previous evaluation differs')
            print('Final held-out evaluation already complete.',flush=True);return
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=NIDDL2D().to(device);model.load_state_dict(saved['model']);model.eval()
        rows=[];summary=[]
        for split in ['validation','test']:
            x,y=load_pairs(manifest,split);micro=saved['config']['protocol']['physical_microbatch'];values=[]
            with torch.no_grad():
                for start in range(0,len(x),micro):
                    xx=torch.tensor(x[start:start+micro].astype(np.float32),device=device);yy=torch.tensor(y[start:start+micro].astype(np.float32),device=device)
                    pred=model(xx);l1=(pred-yy).abs().mean(dim=(1,2,3)).cpu().numpy()
                    for offset,value in enumerate(l1):
                        frame=manifest['pairs'][split][start+offset];values.append(float(value))
                        rows.append(dict(split=split,video=frame['video'],noise_group=frame['group'],source_frame_1based=frame['frame_0based']+1,native_l1=float(value)))
            summary.append(dict(split=split,frames=len(values),mean_native_l1=float(np.mean(values)),selected_epoch=100))
        write_csv(output/'heldout_native_l1.csv',rows);write_csv(output/'heldout_summary.csv',summary)
        atomic_json(marker,dict(model_content_sha256=done['model_content_sha256'],selected_epoch=100,metrics='native L1; no normalization or test-based model selection',summary=summary))
        print('NIDDL FINAL-MODEL HELD-OUT EVALUATION COMPLETE',flush=True)
        for row in summary:print(row,flush=True)

if __name__=='__main__':main()
