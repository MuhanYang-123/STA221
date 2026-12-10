"""CPU-only functional checks; tiny test images are not scientific results."""
import hashlib,importlib.util,json,sys,tempfile
from pathlib import Path
import numpy as np,tifffile,torch
ROOT=Path(__file__).resolve().parents[1]

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.manual_seed(42);torch.set_num_threads(2)
 deep=module('deep','experiment_deepcad_selfsupervised_v1/deepcad_paper_backbone.py');nd=module('nd','experiment_niddl_paper_training_v1/paper_model.py')
 model=deep.DeepCADPaper3D();x=torch.randn(1,1,8,16,16);y=model(x);assert y.shape==x.shape and torch.isfinite(y).all();y.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());del model,x,y
 model=nd.NIDDL2D();assert sum(p.numel() for p in model.parameters())==294433
 x=torch.randn(2,1,17,19);y=model(x);assert y.shape==x.shape and torch.isfinite(y).all();y.abs().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());del model,x,y
 print('PASS: both networks preserve shape, produce finite outputs and support backward')
 sys.path.insert(0,str(ROOT/'experiment_deepcad_selfsupervised_v1'))
 import train_selfsupervised as dc
 split=module('split','experiment_fixed_split_v1/fixed_split_plan.py')
 for start in [1,101,201]:assert [sum(split.noise_group(n,'per_split_25')==g for n in range(start,start+100)) for g in [1,2,3,4]]==[25]*4
 sys.path.insert(0,str(ROOT/'inference'));from common import Reader
 from stream_inference import predict_to_tiff
 metrics=module('q','metrics/quality_metrics.py')
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);video=np.broadcast_to(np.arange(64,dtype=np.uint16)[:,None,None],(64,16,16)).copy();path=tmp/'noisy.tif';tifffile.imwrite(path,video,photometric='minisblack')
  manifest={'videos':[{'video':1,'group':1,'split':'train','shape':[64,16,16],'noisy':{'path':str(path)}}],'normalization':{'scale':10},'seed':42}
  dataset=dc.SelfSupervisedVideoPatches(manifest,'train',(8,16,16),1);x,y,_,_=dataset[0];assert x.shape==(1,8,16,16) and torch.allclose(y-x,torch.full_like(x,.1),atol=1e-6);dataset.close()
  raw=np.random.default_rng(42).integers(0,65536,size=(13,11,12),dtype=np.uint16);path=tmp/'volume.tif';tifffile.imwrite(path,raw,photometric='minisblack')
  with Reader(path,'uint16') as reader:predict_to_tiff(torch.nn.Identity(),reader,tmp/'identity.tif',(8,8,8),14072.,torch.device('cpu'),False)
  assert np.allclose(tifffile.imread(tmp/'identity.tif'),raw,atol=.03,rtol=1e-6)
  clean=np.full((3,16,16),1000,dtype=np.uint16);pred=clean.astype(np.float32)+np.array([1,10,100],dtype=np.float32)[:,None,None]
  tifffile.imwrite(tmp/'clean.tif',clean,photometric='minisblack');tifffile.imwrite(tmp/'pred.tif',pred,photometric='minisblack')
  h=hashlib.sha256(clean.astype('<u2').tobytes()).hexdigest();result,ssim=metrics.evaluate(tmp/'clean.tif',tmp/'pred.tif',h)
  expected=np.mean(np.array([1,10,100],dtype=float)**2)/65535.**2;assert np.isclose(result['mse_01_clipped'],expected,rtol=1e-10);assert np.isclose(result['psnr_01_clipped_db'],-10*np.log10(expected));assert ssim.shape==(3,) and np.isclose(result['ssim_mean'],ssim.mean())
 print('PASS: split balance, noisy-frame interlacing, overlap/tail blending and metric aggregation')
 source=json.loads((ROOT/'third_party/NIDDL_SOURCE.json').read_text());assert hashlib.sha256((ROOT/'experiment_niddl_paper_training_v1/niddl_official_unet.py').read_bytes()).hexdigest()==source['sha256']
 for r in json.loads((ROOT/'docs/copied_source_manifest.json').read_text()):assert hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256']
 print('PASS: original-source hashes and NIDDL upstream identity')
if __name__=='__main__':main()
