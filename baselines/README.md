# Baselines

The code behind the three published methods compared with SlicePoser in Table 1 of the paper.
Each reads the same slices as `scripts/predict.py`, from image files, places them in the
volume of a SlicePoser run folder, and writes `poses.csv` in the same format, so
`scripts/evaluate.py` scores every method alike.

| Method | Scripts | Source |
|---|---|---|
| Multi-start SLSQP, MAE or MI | `run_optim.py` | [NH-RS2V-baselines](https://github.com/xaf-cv/NH-RS2V-baselines) (Frolov et al., 2025), run unchanged |
| LoFTR-S2V, released or fine-tuned | `run_loftr.py`, `train_loftr.py` | the same repository and its released weights |
| SVRnet, as published or with our augmentation | `train_svrnet.py`, `run_svrnet.py` | [SVRnet](https://github.com/farrell236/SVRnet) (Hou et al., 2018), ported to PyTorch |

## Set-up

The Needles & Haystacks code and weights are fetched, not included. Its dependencies need
Python 3.11 or 3.12. From the repository root, in the environment that runs SlicePoser:

```bash
bash baselines/setup.sh --weights --env
```

This clones the two repositories at the commits the scripts were written against, downloads
the released LoFTR-S2V weights (116 MB) and checks their hash, and builds a virtual environment
in `baselines/third_party/venv` that adds their dependencies (`requirements.txt`) to SlicePoser's.
Every command below runs from the repository root with:

```bash
export PYTHONPATH=src:baselines
PY=baselines/third_party/venv/bin/python
```

## Usage

Each script takes a run folder written by `scripts/train.py`, for its prepared volume and mask.
The runners take the slice arguments of `predict.py` and choose the same field of view, so
every method reads the same slices. The training scripts draw slices at one field of view,
`--fov` in mm: give the one `predict.py` printed.

```bash
# Multi-start SLSQP: 2048 starts per slice, about a minute per slice on 32 cores
$PY baselines/run_optim.py --run runs/case1 --pixel-size 0.1 --loss-name MI slices/*.png

# LoFTR-S2V with the released weights, then fine-tuned on the run's volume (about 8 h on one GPU)
$PY baselines/run_loftr.py --run runs/case1 --pixel-size 0.1 slices/*.png
$PY baselines/train_loftr.py --run runs/case1 --fov 115 --augment intensity,geometric,destructive
$PY baselines/run_loftr.py --run runs/case1 --pixel-size 0.1 \
    --ckpt runs/case1/loftr/model.ckpt --out runs/case1/loftr_finetuned slices/*.png

# SVRnet as published; add --augment intensity,geometric,destructive for our augmentation
$PY baselines/train_svrnet.py --run runs/case1 --fov 115
$PY baselines/run_svrnet.py --run runs/case1 --pixel-size 0.1 slices/*.png

python scripts/evaluate.py runs/case1/optim_mi/poses.csv reference.csv
```

Each writes `poses.csv` to a folder named after the method in the run folder (`optim_mi`,
`loftr`, `svrnet`), or to `--out`. The training scripts draw slices with the run's sampler,
its plane, angle range and centre margin, at the one field of view given. Their optimiser
writes temporary files to `/dev/shm` and `/tmp/g_s_slice`.

## Tests

```bash
PYTHONPATH=src:baselines $PY -m pytest baselines/tests -q
```

The LoFTR-S2V tests that train need a GPU and the released weights; the others run on the CPU.
