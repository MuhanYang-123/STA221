"""Native-intensity DeepCAD inference using the preserved rolling Hann engine."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiment_deepcad_selfsupervised_v1'))
import torch
from deepcad_paper_backbone import DeepCADPaper3D
from train_selfsupervised import load_own_checkpoint,model_content_hash
from common import Reader,fingerprint,atomic_json
from stream_inference import predict_to_tiff

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['checkpoint','input','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--no-amp',action='store_true');a=p.parse_args()
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu or a CUDA environment')
 if a.output.exists() or a.output.with_suffix('.json').exists():raise FileExistsError('Preserving existing output: '+str(a.output))
 if a.input.resolve()==a.output.resolve():raise ValueError('Input and output must differ')
 saved=load_own_checkpoint(a.checkpoint);cfg=saved['config']
 if 'self-supervised' not in cfg.get('training_method',''):raise ValueError('Expected the self-supervised DeepCAD checkpoint')
 for name,expected in cfg.get('code_hashes',{}).items():
  src=ROOT/'experiment_deepcad_selfsupervised_v1'/name
  if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError('Checkpoint/backbone training-code mismatch: '+name)
 norm=cfg['normalization'];scale=float(norm['scale'])
 if scale<=0 or norm.get('offset',0)!=0 or norm.get('clip',False):raise ValueError('Unsupported intensity normalization')
 patch=tuple(cfg['patch']);device=torch.device(a.device);model=DeepCADPaper3D().to(device);model.load_state_dict(saved['model'],strict=True);model.eval();torch.set_num_threads(2)
 a.output.parent.mkdir(parents=True,exist_ok=True);partial=a.output.with_name(a.output.stem+'.partial.tif')
 if partial.exists():raise FileExistsError('Preserving existing partial: '+str(partial))
 before=fingerprint(a.input)
 with Reader(a.input,'uint16') as reader:
  if any(n<k for n,k in zip(reader.shape,patch)):raise ValueError('Video must be at least as large as one inference patch')
  predict_to_tiff(model,reader,partial,patch,scale,device,device.type=='cuda' and not a.no_amp)
 if fingerprint(a.input)!=before:raise ValueError('Input changed during inference')
 partial.replace(a.output)
 atomic_json(a.output.with_suffix('.json'),dict(input=before,output=fingerprint(a.output),checkpoint=str(a.checkpoint.resolve()),epoch=saved['epoch'],model_content_sha256=model_content_hash(saved['model']),patch=list(patch),stride=[max(1,patch[0]//2),max(1,3*patch[1]//4),max(1,3*patch[2]//4)],normalization=norm,output_units='native float32, not clipped or display enhanced'))
 print('DEEPCAD INFERENCE COMPLETE: '+str(a.output))
if __name__=='__main__':main()
