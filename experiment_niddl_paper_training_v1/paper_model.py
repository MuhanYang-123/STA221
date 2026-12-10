"""Official NIDDL 2D UNet_fixed; only native-size padding/cropping is added."""
import hashlib,importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

SOURCE_SHA256='647294462874b464b04b1143e32f92ca058775f9ddce7ca4195055d5dce5f50e'

class NIDDL2D(nn.Module):
    def __init__(self):
        super().__init__()
        source=Path(__file__).with_name('niddl_official_unet.py')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:raise ValueError('Official backbone changed')
        spec=importlib.util.spec_from_file_location('verified_niddl_paper_unet',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.network=module.UNet_v(in_channels=1,out_channels=32)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=1:raise ValueError('Expected B,1,H,W independent frames')
        h,w=x.shape[-2:];ph,pw=(-h)%16,(-w)%16
        if ph or pw:x=F.pad(x,(0,pw,0,ph),mode='reflect' if ph<h and pw<w else 'replicate')
        return self.network(x)[...,:h,:w]
