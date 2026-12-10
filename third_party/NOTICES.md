# Third-party notices

This source distribution uses GNU GPL version2; see the complete root LICENSE.
It does not relicense upstream work under MIT or another permissive license.

## NIDDL

The NIDDL backbone is copied unchanged from shiveshc/NIDDL at the revision and
path recorded in NIDDL_SOURCE.json. The authors' GPL-2.0 license text is retained
both at the repository root and next to the copied model as NIDDL_LICENSE.
The project wrapper adds reflection padding/cropping; the trainer implements the
project's explicit100-epoch, L1-loss protocol. These are project additions, not
claims about the default settings in every upstream release.

## DeepCAD

The original cabooster/DeepCAD repository distributes its source under GNU GPLv2:
https://github.com/cabooster/DeepCAD/blob/master/LICENSE
The project's deepcad_paper_backbone.py is a standalone implementation informed
by the paper and the pinned official architecture reference. It is not presented
as the authors' unchanged trainer. Original attribution is retained in its header.

## Other dependencies

PyTorch, NumPy, SciPy, tifffile and Matplotlib are installed separately through
requirements.txt. Their binary distributions are not bundled here and retain
their respective licenses. Source TIFFs and model checkpoints are not included.
