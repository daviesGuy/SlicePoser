# SlicePoser

SlicePoser places 2-D slices of a specimen (histology, photographs, PS-OCT) in a 3-D volume
of the same specimen (MRI, CT). A pose-prediction network is trained on slices simulated from the volume
alone, and contrast-invariant [anatomix](https://github.com/neel-dey/anatomix) features along with a 
novel augmentation suite allow generalisation to new domains at inference. Network predictions are
refined using a short intensity-based registration.

![Overview](assets/overview.png)

## Installation

SlicePoser needs Python 3.11 or later and a GPU for training. Install
[PyTorch](https://pytorch.org/get-started/previous-versions/) 2.6 to 2.15 and torchvision for your CUDA version,
then the rest:

```bash
git clone https://github.com/daviesGuy/SlicePoser.git
cd SlicePoser
pip install -r requirements.txt
```

The scripts import the library from `src/`; run them from the repository root with
`PYTHONPATH=src`, or `export PYTHONPATH=src` once. The 2-D anatomix weights are downloaded
on first use; `--anatomix-weights` takes a local copy instead. `--wandb` logs training to
Weights & Biases and needs `pip install wandb`.

## Usage

```bash
export PYTHONPATH=src

# 1. Train a network on the volume (about 8 h on one L40 GPU for the default 5000 epochs)
python scripts/train.py --volume t2.nii.gz --mask brain.nii.gz --out runs/case1

# 2. Place slices: image files and their pixel size in mm
python scripts/predict.py --run runs/case1 --pixel-size 0.1 slices/*.png
```

`train.py` takes any 3-D NIfTI volume and an optional tissue mask on any grid. It
reorients the volume to RAS, resamples it to isotropic voxels, crops it to the tissue and
scales the tissue to [0.05, 1] with the background at 0. The run folder holds the prepared
`volume.nii.gz` and `mask.nii.gz`, `check.png` (three planes through the volume with the
mask outline; look at it before a long run), `train.log` and `model.pt`.

`predict.py` takes PNG, JPEG, TIFF (8 or 16 bit) or 2-D NIfTI files. It finds the tissue as
everything that differs from the colour of the image border (`--masks` gives tissue masks
instead), and inverts images on a bright background (`--invert` and `--no-invert` force it).
It writes to `runs/case1/predictions/`:

| File | Content |
|---|---|
| `poses.csv` | one row per image: the nearest anatomical plane and the tilt from it, the image centre and slice normal in world mm, and `m00` to `m23`, the top three rows of the 4x4 matrix from image pixel (column, row, 0, 1) to world mm |
| `<image>.nii.gz` | the slice placed in world space; open it over `volume.nii.gz` in any NIfTI viewer (ITK-SNAP, 3D Slicer, FSLeyes) |
| `<image>.png` | the slice as the network saw it, beside the volume cut at its pose |

## Choosing settings

The defaults are the configuration of the paper, used unchanged on all six of its datasets.
Run `python scripts/train.py --help` for every option.

- **Voxel size.** A slice is 256 pixels across and spans 128 to 512 voxels of the volume by
  default (`--fov-range`, in mm). If the specimen spans more than about 400 voxels, downsampling using `--voxel-size` is recommended.
- **Orientation.** By default the slices are drawn at every orientation, as in all results of
  the paper. If the cutting plane is known, a restricted sampling range can narrow the task and can shorten training:
  `--plane coronal --angle-range 25` keeps each of the three angles of a slice within 25
  degrees of the coronal plane. The planes refer to the axes of the prepared RAS volume.
- **Position.** The centre of sampled slices is drawn from the middle 60% of each axis (`--center-margin
  0.2`). 
- **Augmentation.** Three groups, all on by default (`--augment`): intensity (CLAHE, gamma,
  sharpness, contrast, brightness, inversion, a Bezier curve, random convolution, noise),
  geometric (stretch and thin-plate-spline warp) and destructive (holes and edits of the tissue
  outline).
- **Training length.** Default is 5000 epochs of 100 steps (`--epochs`)
- **Field of view at inference.** `predict.py` reads each slice so that the largest tissue
  spans 90% of it, within the trained range; `--fov` sets it in mm.
- **Refinement.** On by default, about 0.2 s per slice on a GPU; `--no-refine` keeps the
  network's poses.

## Baselines

`baselines/` holds the code of the three published methods of Table 1: multi-start SLSQP and
LoFTR-S2V (Frolov et al., 2025), and SVRnet (Hou et al., 2018). They read the same slices and
write the same `poses.csv`; see [baselines/README.md](baselines/README.md).

## Tests

```bash
pip install pytest
PYTHONPATH=src python -m pytest tests -q
```

The tests are synthetic and run on the CPU in about 10 s. `ANATOMIX_WEIGHTS=<file>` adds a
test of the released anatomix weights.

