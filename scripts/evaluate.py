"""Compare predicted slice poses with reference poses.

    python scripts/evaluate.py runs/case1/predictions/poses.csv reference.csv

Both files are in the format predict.py writes; only the image name, width, height and matrix
columns are read. For each image in both, the error of the rotation in degrees and the distance
in mm between where the two poses put the image centre. Writes errors.csv beside the predictions.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from slices import read_poses


def rotation(matrix: np.ndarray) -> np.ndarray:
    """The rotation of a slice-to-world matrix, its columns scaled to unit length."""
    return matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)


def main() -> None:
    """Match the images of the two files, score each and print the medians."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predicted", help="poses.csv from predict.py")
    parser.add_argument("reference", help="reference poses, same format")
    args = parser.parse_args()
    predicted, reference = read_poses(args.predicted), read_poses(args.reference)
    names = [name for name in predicted if name in reference]
    if not names:
        raise SystemExit("no image is in both files")
    rows = []
    for name in names:
        (a, shape), (b, _) = predicted[name], reference[name]
        cos = (np.trace(rotation(a).T @ rotation(b)) - 1) / 2
        centre = np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2, 0.0, 1.0])
        rows.append((name, float(np.degrees(np.arccos(np.clip(cos, -1, 1)))), float(np.linalg.norm((a - b) @ centre))))
    out = Path(args.predicted).with_name("errors.csv")
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "rotation_deg", "centre_mm"])
        writer.writerows([name, f"{rot:.3f}", f"{dist:.4f}"] for name, rot, dist in rows)
    for name, rot, dist in rows:
        print(f"{name:30s} {rot:7.2f} deg {dist:8.2f} mm")
    rot, dist = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    print(f"{len(rows)} images: median rotation error {np.median(rot):.2f} deg, median centre error {np.median(dist):.2f} mm")
    missing = len(predicted) - len(names)
    if missing:
        print(f"{missing} predicted images have no reference")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
