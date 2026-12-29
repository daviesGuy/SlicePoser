# SlicePoser

SlicePoser predicts the rigid pose of 2-D slices (histology, photographs, PS-OCT) in a 3-D volume
of the same specimen (MRI, CT). A pose-regression network is trained per-subject on slices simulated from the volume
alone, and contrast-invariant [anatomix](https://github.com/neel-dey/anatomix) features along with a 
novel augmentation suite allow generalisation to new domains at inference. Network predictions are
refined using a short intensity-based registration.

![Overview](assets/overview.png)

## Installation

Tested with Python 3.11 and PyTorch 2.6.

```bash
git clone https://github.com/daviesGuy/SlicePoser.git
cd SlicePoser
pip install -r requirements.txt
export PYTHONPATH=src
```

Training uses around 4GB of VRAM on a single GPU at the default batch size. The weights of the 2D anatomix UNet
([`anatomix-dev-2d`](https://huggingface.co/neeldey/anatomix/blob/main/anatomix-dev-2d.pth), 126 MB) are downloaded on
first use, or pass a local copy with `--anatomix-weights`.

## Usage

Train a network on your volume (about 8 h on an L40 GPU):

```bash
python scripts/train.py --volume t2.nii.gz --mask brain.nii.gz --out runs/case1
```

Providing a mask is optional but strongly recommended. In the case no mask is passed, it is estimated with an Otsu threshold. Check its outline in
`runs/case1/check.png` before leaving the network to train.

Then place your slices, giving their pixel size in mm:

```bash
python scripts/predict.py --run runs/case1 --pixel-size 0.1 slices/*.png
```

Slices can be PNG, JPEG, TIFF or 2D NIfTI files, and again passing a tissue mask is recommended. Results are saved in
`runs/case1/predictions`:

- `poses.csv`: the plane, tilt, centre, normal and pixel-to-world matrix of each slice
- `<image>.nii.gz`: the slice in its predicted position, to overlay on `runs/case1/volume.nii.gz`
- `<image>.png`: the slice next to the matching cut through the volume

## Options

We used the defaults for every dataset in the paper. The most useful options for
new data are:

- `--voxel-size`: downsample the volume, recommended if it is more than about 400 voxels across
- `--plane coronal --angle-range 25`: only train on slices close to a known cutting plane
- `--center-margin`: how close to the ends of the volume to train (by default, slices are centred in the middle
  60% of each axis)
- `--augment`: any of `intensity`, `geometric` and `destructive` (all on by default)
- `--epochs`: 5000 by default
- `--no-refine`: skip the registration after the network prediction

See `--help` for the rest.

## Baselines

Code for the methods we compared against is in [baselines/](baselines/README.md): multi-start SLSQP and
LoFTR-S2V (Frolov et al., 2025), and SVRnet (Hou et al., 2018).

## Tests

```bash
pip install pytest
PYTHONPATH=src python -m pytest tests -q
```

