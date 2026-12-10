# Reproducibility record

## What is preserved

The development noise/split scripts, DeepCAD trainer/backbone, NIDDL
trainer/backbone/config, benchmark-noise generator and quality-metric core are
copied from the project. `copied_source_manifest.json` lists SHA256 values of
preserved files. The CPU smoke test verifies these values and the official
NIDDL backbone's pinned source hash.

The new CLI, DeepCAD inference entry point, lightweight inference I/O subset,
metric entry point, documentation and tests are release packaging additions.
The rolling Hann-blending inference engine and quality-metric formulas are
preserved from the benchmark. This repo does not change output gains to make
DeepCAD match GT, or reuse a superseded NIDDL checkpoint under the epoch100 name.

## Required external artifacts

1. Original300 development TIFFs and their provenance.
2. The separate80 benchmark TIFFs and their official ROI metadata, if testing
   neuronal trace fidelity in addition to the included image-quality metrics.
3. The saved original training configurations/manifests, runtime metadata and
   checkpoints, if reproducing the exact previously reported table.
4. The per-video calibrated-noise JSON files, including alpha, fingerprints and
   decoded clean-pixel hashes.

Original paths are not portable checkpoint metadata. Regenerating a manifest at
a new path changes its fingerprint/hash; exact original checkpoint replay may
require retaining the original manifest and file identity or a separately
reviewed relocation procedure. Do not bypass frozen-input checks silently.
NIDDL's original predictor checks its archived code hashes. The copied training
files must remain unchanged when using those archived checkpoints.

## Original settings versus release environment

The original MSBC model runtime reported PyTorch2.4.0+cu121. This release provides
an explicit portable requirements set for CPU validation; it does not claim that
every dependency exactly matches the historical GPU environment. Record
`python --version`, `pip freeze`, GPU/CUDA versions, script hashes and final
configuration hashes for any new run. CUDA kernels and floating-point summation
order can affect numerical results despite fixed seeds.

DeepCAD: training seed42,20 epochs, best noisy-pair validation checkpoint
(originally epoch16), Adam5e-5 with betas(0.5,0.9), batch1, training/validation
8 patches/video,64 raw frames split to32-frame pairs, patch64x64, training-only
p99.9 normalization (originally14072), AMP on CUDA unless disabled.

NIDDL: fresh seed42,100 epochs, L1, Adam1e-3, betas(0.9,0.999), epsilon1e-8,
no weight decay, effective batch50/microbatch2,1000 fixed training pairs,
final epoch100. Native250x250, pad256x256 internally; no native-intensity
normalization, AMP, gradient clipping, augmentation or temporal channels.

## Limits on claims

The original simulated-video acquisition frame rate remains unverified. The
15fps shown in presentation files is playback only. The simulator's configuration
and source-scene identities must be recovered before asserting full simulation
reproduction or scene-independent train/test splits. Shared filenames across
separate source archives alone do not prove or disprove common ancestry.

The benchmark compares models with different supervision and checkpoint-selection
rules. It does not isolate the effect of architecture. NIDDL has clean training
labels; DeepCAD does not use clean targets. Report the observed DeepCAD native
intensity underestimation rather than correcting predictions against test GT.
Mean video PSNR must not be replaced by PSNR of group-average MSE.
