

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .dataset_patch_v2_2 import (
    GatedPatchRefinerDataset,
    boundary_band,
    dilate,
    distance_channel,
    edge_channel,
    gap_risk_from_box,
    read_csv,
    read_mask,
    read_rgb,
)


PROVIDERS = ["sam2_box", "yolo_all_sam2_large", "sam3_gtbox"]


class ProviderAwarePatchRefinerDataset(GatedPatchRefinerDataset):


    def __init__(self, manifest: str | Path, image_size: int = 512, split: str | None = None, provider: str | None = None) -> None:
        self.manifest = Path(manifest)
        self.root = self.manifest.parent
        rows = read_csv(self.manifest)
        self.rows = [
            row
            for row in rows
            if (split is None or row["split"] == split) and (provider is None or row.get("provider_name", "sam2_box") == provider)
        ]
        self.image_size = image_size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[idx]
        size = self.image_size
        rgb = read_rgb(self.resolve(row["image_path"]), size)
        target = read_mask(self.resolve(row["target_mask"]), size)
        point = read_mask(self.resolve(row["sam2_point_mask"]), size)
        anchor = read_mask(self.resolve(row["sam2_box_mask"]), size)
        gap_supervision = read_mask(self.resolve(row["gap_roi_mask"]), size)
        thin_supervision = read_mask(self.resolve(row["thin_roi_mask"]), size)

        union = np.maximum(point, anchor)
        inter = point * anchor
        anchor_minus_point = np.clip(anchor - point, 0, 1)
        point_minus_anchor = np.clip(point - anchor, 0, 1)
        anchor_boundary = boundary_band(anchor, radius=5)
        anchor_gap_risk = gap_risk_from_box(anchor)
        dist_inside_anchor = distance_channel(anchor, invert=False)
        dist_outside_anchor = distance_channel(anchor, invert=True)
        rgb_edge = edge_channel(rgb)

        add_roi = np.maximum.reduce(
            [
                dilate(anchor_boundary, 5),
                dilate(point_minus_anchor, 7),
                dilate(rgb_edge * (1.0 - anchor), 3),
            ]
        )
        remove_roi = (anchor > 0).astype(np.float32)
        target_boundary = boundary_band(target, radius=4)
        provider_name = row.get("provider_name", "sam2_box")
        provider_index = PROVIDERS.index(provider_name) if provider_name in PROVIDERS else 0
        provider_onehot = np.zeros((len(PROVIDERS), size, size), dtype=np.float32)
        provider_onehot[provider_index, :, :] = 1.0

        channels = [
            rgb.transpose(2, 0, 1),
            point[None, ...],
            anchor[None, ...],
            union[None, ...],
            inter[None, ...],
            anchor_minus_point[None, ...],
            point_minus_anchor[None, ...],
            anchor_boundary[None, ...],
            anchor_gap_risk[None, ...],
            dist_inside_anchor[None, ...],
            dist_outside_anchor[None, ...],
            rgb_edge[None, ...],
            provider_onehot,
        ]
        x = np.concatenate(channels, axis=0).astype(np.float32)
        add_target = np.clip(target - anchor, 0, 1)
        remove_target = np.clip(anchor - target, 0, 1)

        return {
            "x": torch.from_numpy(x),
            "target": torch.from_numpy(target[None, ...].astype(np.float32)),
            "anchor": torch.from_numpy(anchor[None, ...].astype(np.float32)),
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
            "provider_name": provider_name,
        }

