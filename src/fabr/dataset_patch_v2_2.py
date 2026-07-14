

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset_patch_v2 import boundary_band, dilate, gap_risk_from_box, read_csv, read_mask, read_rgb


def distance_channel(mask: np.ndarray, invert: bool = False, normalizer: float = 64.0) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    src = 1 - binary if invert else binary
    dist = cv2.distanceTransform(src, cv2.DIST_L2, 3).astype(np.float32)
    return np.clip(dist / normalizer, 0.0, 1.0)


def edge_channel(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return (edges > 0).astype(np.float32)


class GatedPatchRefinerDataset(Dataset):


    def __init__(self, manifest: str | Path, image_size: int = 512, split: str | None = None) -> None:
        self.manifest = Path(manifest)
        self.root = self.manifest.parent
        rows = read_csv(self.manifest)
        self.rows = [row for row in rows if split is None or row["split"] == split]
        self.image_size = image_size

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[idx]
        size = self.image_size
        rgb = read_rgb(self.resolve(row["image_path"]), size)
        target = read_mask(self.resolve(row["target_mask"]), size)
        point = read_mask(self.resolve(row["sam2_point_mask"]), size)
        box = read_mask(self.resolve(row["sam2_box_mask"]), size)
        gap_supervision = read_mask(self.resolve(row["gap_roi_mask"]), size)
        thin_supervision = read_mask(self.resolve(row["thin_roi_mask"]), size)

        union = np.maximum(point, box)
        inter = point * box
        box_minus_point = np.clip(box - point, 0, 1)
        point_minus_box = np.clip(point - box, 0, 1)
        box_boundary = boundary_band(box, radius=5)
        box_gap_risk = gap_risk_from_box(box)
        dist_inside_box = distance_channel(box, invert=False)
        dist_outside_box = distance_channel(box, invert=True)
        rgb_edge = edge_channel(rgb)

                                                                             
                                                                              
                                                          
        add_roi = np.maximum.reduce(
            [
                dilate(box_boundary, 5),
                dilate(point_minus_box, 7),
                dilate(rgb_edge * (1.0 - box), 3),
            ]
        )
        remove_roi = (box > 0).astype(np.float32)
        target_boundary = boundary_band(target, radius=4)

        channels = [
            rgb.transpose(2, 0, 1),
            point[None, ...],
            box[None, ...],
            union[None, ...],
            inter[None, ...],
            box_minus_point[None, ...],
            point_minus_box[None, ...],
            box_boundary[None, ...],
            box_gap_risk[None, ...],
            dist_inside_box[None, ...],
            dist_outside_box[None, ...],
            rgb_edge[None, ...],
        ]
        x = np.concatenate(channels, axis=0).astype(np.float32)
        add_target = np.clip(target - box, 0, 1)
        remove_target = np.clip(box - target, 0, 1)

        return {
            "x": torch.from_numpy(x),
            "target": torch.from_numpy(target[None, ...].astype(np.float32)),
            "anchor": torch.from_numpy(box[None, ...].astype(np.float32)),
            "add_roi": torch.from_numpy(add_roi[None, ...].astype(np.float32)),
            "remove_roi": torch.from_numpy(remove_roi[None, ...].astype(np.float32)),
            "gap_supervision": torch.from_numpy(gap_supervision[None, ...].astype(np.float32)),
            "target_boundary": torch.from_numpy(target_boundary[None, ...].astype(np.float32)),
            "target_thin": torch.from_numpy(thin_supervision[None, ...].astype(np.float32)),
            "add_target": torch.from_numpy(add_target[None, ...].astype(np.float32)),
            "remove_target": torch.from_numpy(remove_target[None, ...].astype(np.float32)),
            "patch_id": row["patch_id"],
            "stem": row["stem"],
            "split": row["split"],
            "kind": row["kind"],
        }
