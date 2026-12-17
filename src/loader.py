"""Batches of simulated slices of one volume, augmented, with their poses."""

from collections.abc import Iterator

import torch

from augment import GROUPS, STRETCH, IntensityAugmenter, normalize_volume, outline_edit, random_cutout, tps_aug
from geometry import Pose, sample_at_coords
from sampler import SIZE, SamplerConfig, draw_poses, plane_coords, read_planes, stretch_matrices


class SliceLoader:
    """An iterable of ``steps`` batches of ``(slices, poses)`` drawn on the fly from one volume.

    Each batch: draw poses (with the stretch) -> read -> outline edit -> intensity -> TPS warp
    -> cutout. The pose is that of the unwarped plane; the mask only guides the augmentation.

    Args:
        volume: ``(D, H, W)`` volume; scaled to ``[0, 1]`` here.
        cfg: where slices are drawn.
        batch_size: slices per batch.
        steps: batches per pass.
        mask: optional ``(D, H, W)`` tissue mask on the volume's grid; the destructive group needs it.
        augment: the augmentation groups to apply, from `augment.GROUPS`.
        device: device to hold the volume and build batches on.
        seed: seed of the draws; ``None`` draws from the global generators. kornia's CLAHE
            always draws from the global generator.
    """

    def __init__(self, volume: torch.Tensor, cfg: SamplerConfig, batch_size: int, steps: int,
                 mask: torch.Tensor | None = None, augment: tuple[str, ...] = GROUPS,
                 device: torch.device | str | None = None, seed: int | None = None) -> None:
        unknown = set(augment) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown augmentation groups {sorted(unknown)}; choose from {GROUPS}")
        if "destructive" in augment and mask is None:
            raise ValueError("the destructive augmentation needs a tissue mask")
        self.device = torch.device(device) if device is not None else volume.device
        self.volume = normalize_volume(volume.to(self.device))
        self.mask = mask.to(self.device) if mask is not None else None
        self.shape: tuple[int, int, int] = tuple(volume.shape)
        self.cfg, self.batch_size, self.steps, self.augment = cfg, batch_size, steps, tuple(augment)
        self.generator = None if seed is None else torch.Generator().manual_seed(seed)
        self.aug_generator = None if seed is None else torch.Generator(self.device).manual_seed(seed)
        self.intensity = IntensityAugmenter(generator=self.aug_generator).to(self.device)

    def _support_at(self, coords: torch.Tensor) -> torch.Tensor:
        """The tissue mask at ``(B, 3, h, w)`` coordinates, ``(B, 1, h, w)`` bool."""
        return (sample_at_coords(self.mask, coords) > 0.5).unsqueeze(1)

    @torch.no_grad()
    def batch(self) -> tuple[torch.Tensor, Pose]:
        """One batch: ``(B, 1, SIZE, SIZE)`` slices and their poses in voxels."""
        pose = draw_poses(self.cfg, self.shape, self.batch_size, self.generator)
        stretch = stretch_matrices(self.batch_size, STRETCH, self.generator) if "geometric" in self.augment else None
        pose = pose.to(self.device)
        coords = plane_coords(self.shape, pose, SIZE, None if stretch is None else stretch.to(self.device))
        slices = read_planes(self.volume, coords)
        tissue = None if self.mask is None else self._support_at(coords)
        if "destructive" in self.augment:
            removed = outline_edit(tissue, self._support_at, self.shape, coords, pose.R, pose.t,
                                   generator=self.aug_generator)
            edited = removed.flatten(1).any(1).view(-1, 1, 1, 1)
            tissue = tissue & ~removed
            slices = slices.masked_fill(edited & ~tissue, 0.0)
        if "intensity" in self.augment:
            slices = self.intensity(slices, tissue)
        if "geometric" in self.augment:
            slices, valid = tps_aug(slices, generator=self.generator)
            slices = slices.masked_fill(~valid, 0.0)
        if "destructive" in self.augment:
            slices = random_cutout(slices, generator=self.aug_generator, mask=tissue)
        return slices, pose

    def __iter__(self) -> Iterator[tuple[torch.Tensor, Pose]]:
        """Yield ``steps`` batches."""
        for _ in range(self.steps):
            yield self.batch()

    def __len__(self) -> int:
        """Batches per pass."""
        return self.steps
