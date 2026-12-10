# References

Please cite the upstream methods when using their networks or methodology.
This repository is a project reproduction/adaptation, not an official implementation.

## DeepCAD

Li, X., Zhang, G., Wu, J., et al. Reinforcing neuron extraction and spike inference
in calcium imaging using deep self-supervised denoising. Nature Methods18,
1395–1400 (2021). https://doi.org/10.1038/s41592-021-01225-0

Official code: https://github.com/cabooster/DeepCAD
Architecture reference revision: `fe05b7dc130393cae98710325001ea437e71b725`.
The project's standalone implementation uses the paper-described
Conv3d–LeakyReLU–GroupNorm order rather than silently taking the repository's
`cr` layer-order default. Training/sampling/normalization adaptations are
reported in the README and code.

## NIDDL

Chaudhary, S., Moon, S. & Lu, H. Fast, efficient, and accurate neuro-imaging
denoising via supervised deep learning. Nature Communications13,5165 (2022).
https://doi.org/10.1038/s41467-022-32886-w

Official code: https://github.com/shiveshc/NIDDL
PyTorch revision: `3592ae7b3c3d5bf98f937c677ff3b117826e0e8d`.
Unmodified backbone: `cnn_archs_pytorch/unet_v.py`, packaged as
`experiment_niddl_paper_training_v1/niddl_official_unet.py`.
SHA256: `647294462874b464b04b1143e32f92ca058775f9ddce7ca4195055d5dce5f50e`.
The official TensorFlow training reference reviewed by the project was revision
`1565065d891d41bce4e03433ec184d210fa1c749`.
