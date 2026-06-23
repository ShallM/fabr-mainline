                      













from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-package", type=Path, required=True, help="Base full-image package with image/GT manifest.")
    parser.add_argument("--provider-mask-dir", type=Path, default=None, help="Directory containing {stem}.png provider masks.")
    parser.add_argument(
        "--provider-mask-key",
        default=None,
        help="Manifest key to use as provider mask when --provider-mask-dir is absent, e.g. sam2_box_mask.",
    )
    parser.add_argument("--provider-name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260611)
    parser.add_argument(
        "--splits",
        default=None,
        help="Optional comma-separated split filter, e.g. val_random31,test_random31. "
        "Filtering does not affect proposal purity; it only limits which images are packaged.",
    )
    parser.add_argument("--point-source", choices=["provider", "sam2_point"], default="provider")
    parser.add_argument("--boundary-limit", type=int, default=4)
    parser.add_argument("--gap-limit", type=int, default=3)
    parser.add_argument("--edge-limit", type=int, default=4)
    parser.add_argument("--stable-count", type=int, default=2)
    parser.add_argument("--bbox-grid", type=int, default=3)
    parser.add_argument("--image-grid", type=int, default=3)
    parser.add_argument("--dedup-cell", type=int, default=96)
    parser.add_argument("--keep-existing", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def rel_or_abs(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def read_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if size is not None and img.size != size:
        img = img.resize(size, Image.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


def read_rgb(path: Path) -> tuple[Image.Image, np.ndarray]:
    img = Image.open(path).convert("RGB")
    return img, np.asarray(img)


def disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def boundary(mask: np.ndarray, radius: int = 5) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    return ((cv2.dilate(binary, disk(radius)) - cv2.erode(binary, disk(radius))) > 0).astype(np.uint8)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return (cv2.dilate((mask > 0).astype(np.uint8), disk(radius)) > 0).astype(np.uint8)


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return (cv2.erode((mask > 0).astype(np.uint8), disk(radius)) > 0).astype(np.uint8)


def thin_region(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, disk(radius))
    band = boundary(binary, radius)
    return (((binary > 0) & ((opened == 0) | (band > 0)))).astype(np.uint8)


def gap_roi(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask, dtype=np.uint8)
    binary = (mask > 0).astype(np.uint8)
    for radius in (5, 9, 15):
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, disk(radius))
        out[(closed > 0) & (binary == 0)] = 1
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx, item in enumerate(hierarchy[0]):
            if item[3] != -1:
                cv2.drawContours(out, contours, idx, 1, thickness=-1)
    return out.astype(np.uint8)


def rgb_edge(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 40, 120)
    edge = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return (edge > 0).astype(np.uint8)


def component_centers(mask: np.ndarray, limit: int, min_area: int = 8) -> list[tuple[int, int, int]]:
    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps: list[tuple[int, int, int]] = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = cents[idx]
        comps.append((area, int(round(cx)), int(round(cy))))
    comps.sort(reverse=True)
    return [(cx, cy, area) for area, cx, cy in comps[:limit]]


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def grid_centers(x0: int, y0: int, x1: int, y1: int, w: int, h: int, grid: int) -> list[tuple[int, int, int]]:
    if grid <= 0:
        return []
    xs = np.linspace(x0, x1, grid + 2)[1:-1] if grid > 1 else np.array([(x0 + x1) / 2.0])
    ys = np.linspace(y0, y1, grid + 2)[1:-1] if grid > 1 else np.array([(y0 + y1) / 2.0])
    out: list[tuple[int, int, int]] = []
    for yy in ys:
        for xx in xs:
            out.append((int(np.clip(round(xx), 0, w - 1)), int(np.clip(round(yy), 0, h - 1)), 1))
    return out


def sample_points(mask: np.ndarray, count: int, rng: random.Random) -> list[tuple[int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or count <= 0:
        return []
    idxs = list(range(len(xs)))
    rng.shuffle(idxs)
    return [(int(xs[i]), int(ys[i]), 1) for i in idxs[:count]]


def crop_fixed(arr: np.ndarray, cx: int, cy: int, size: int, fill: int | tuple[int, int, int]) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = cx - size // 2
    y0 = cy - size // 2
    x1 = x0 + size
    y1 = y0 + size
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x1)
    src_y1 = min(h, y1)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    if arr.ndim == 3:
        out = np.full((size, size, arr.shape[2]), fill, dtype=arr.dtype)
    else:
        out = np.full((size, size), fill, dtype=arr.dtype)
    out[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(path)


def get_provider_mask(args: argparse.Namespace, full_root: Path, row: dict[str, str], size: tuple[int, int]) -> tuple[np.ndarray, Path]:
    stem = row["stem"]
    if args.provider_mask_dir is not None:
        path = args.provider_mask_dir / f"{stem}.png"
    elif args.provider_mask_key:
        path = resolve(full_root, row[args.provider_mask_key])
    else:
        raise ValueError("Either --provider-mask-dir or --provider-mask-key is required.")
    if not path.exists():
        raise FileNotFoundError(f"Missing provider mask for {stem}: {path}")
    return read_mask(path, size), path


def propose_centers(rgb: np.ndarray, anchor: np.ndarray, args: argparse.Namespace, rng: random.Random) -> list[tuple[str, int, int, int]]:
    h, w = anchor.shape
    bnd = boundary(anchor, radius=5)
    bnd_wide = dilate(bnd, radius=24)
    gap = gap_roi(anchor)
    edge = rgb_edge(rgb)
    outside = (anchor == 0).astype(np.uint8)
    edge_near = ((edge == 1) & (bnd_wide == 1) & (outside == 1)).astype(np.uint8)
    dist_out = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    outside_band = ((dist_out <= 80) & (dist_out > 0) & (outside == 1)).astype(np.uint8)
    edge_outside_band = ((edge == 1) & (outside_band == 1)).astype(np.uint8)

    candidates: list[tuple[str, int, int, int]] = []
    for kind, mask, limit in [
        ("provider_gap_risk", gap, args.gap_limit),
        ("provider_boundary", bnd, args.boundary_limit),
        ("rgb_edge_near_anchor", edge_near, args.edge_limit),
        ("rgb_edge_outside_band", edge_outside_band, args.edge_limit),
    ]:
        for cx, cy, area in component_centers(mask, limit=limit):
            candidates.append((kind, cx, cy, area))

    bbox = mask_bbox(anchor)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        margin = max(64, args.patch_size // 4)
        x0 = max(0, x0 - margin)
        y0 = max(0, y0 - margin)
        x1 = min(w - 1, x1 + margin)
        y1 = min(h - 1, y1 + margin)
        for cx, cy, area in grid_centers(x0, y0, x1, y1, w, h, args.bbox_grid):
            candidates.append(("provider_bbox_grid", cx, cy, area))
    else:
        for cx, cy, area in grid_centers(0, 0, w - 1, h - 1, w, h, max(args.image_grid, 3)):
            candidates.append(("empty_provider_image_grid", cx, cy, area))

    for cx, cy, area in grid_centers(0, 0, w - 1, h - 1, w, h, args.image_grid):
        candidates.append(("image_grid", cx, cy, area))

    stable_body = erode(anchor, radius=8)
    stable_bg = (1 - dilate(anchor, radius=80)).astype(np.uint8)
    for cx, cy, area in sample_points(stable_body, args.stable_count, rng):
        candidates.append(("stable_body_provider", cx, cy, area))
    for cx, cy, area in sample_points(stable_bg, args.stable_count, rng):
        candidates.append(("stable_background_provider", cx, cy, area))

    deduped: list[tuple[str, int, int, int]] = []
    seen: set[tuple[int, int, str]] = set()
    for kind, cx, cy, area in candidates:
        key = (cx // args.dedup_cell, cy // args.dedup_cell, kind)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((kind, cx, cy, area))
    return deduped


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    if args.out.exists() and not args.keep_existing:
        shutil.rmtree(args.out)

    full_out = args.out / "full_package"
    patch_out = args.out / "patch_package"
    dirs = {
        "full_provider": full_out / "provider_anchor_masks",
        "images": patch_out / "images",
        "target": patch_out / "masks/target",
        "sam2_point": patch_out / "masks/sam2_point",
        "sam2_box": patch_out / "masks/sam2_box",
        "gap_roi": patch_out / "masks/gap_roi",
        "thin_roi": patch_out / "masks/thin_roi",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    full_root = args.full_package
    rows = read_rows(full_root / "manifest.csv")
    requested_splits = None
    if args.splits:
        requested_splits = {item.strip() for item in args.splits.split(",") if item.strip()}
        rows = [row for row in rows if row.get("split") in requested_splits]
        if not rows:
            raise RuntimeError(f"No rows left after --splits={args.splits}")
    full_rows: list[dict[str, str]] = []
    patch_rows: list[dict[str, str]] = []
    per_kind: dict[str, int] = {}
    per_split: dict[str, int] = {}
    patches_per_stem: dict[str, int] = {}

    for row in rows:
        stem = row["stem"]
        image_path = resolve(full_root, row["image_path"])
        image, rgb = read_rgb(image_path)
        size = image.size
        gt = read_mask(resolve(full_root, row["corrected_mask"]), size)
        provider, provider_source = get_provider_mask(args, full_root, row, size)
        original_point = read_mask(resolve(full_root, row["sam2_point_mask"]), size) if args.point_source == "sam2_point" else provider
        gt_gap = gap_roi(gt)
        gt_thin = thin_region(gt)

        provider_full_path = dirs["full_provider"] / f"{stem}.png"
        save_mask(provider_full_path, provider)

        full_row = dict(row)
        full_row["image_path"] = str(image_path.resolve())
        full_row["corrected_mask"] = str(resolve(full_root, row["corrected_mask"]).resolve())
        full_row["sam2_box_mask"] = f"provider_anchor_masks/{stem}.png"
        if args.point_source == "provider":
            full_row["sam2_point_mask"] = f"provider_anchor_masks/{stem}.png"
        else:
            full_row["sam2_point_mask"] = str(resolve(full_root, row["sam2_point_mask"]).resolve())
        full_row["provider_name"] = args.provider_name
        full_row["provider_anchor_source"] = str(provider_source.resolve())
        full_row["patch_proposal"] = "provider_only_rgb_anchor"
        full_rows.append(full_row)

        centers = propose_centers(rgb, provider, args, rng)
        patches_per_stem[stem] = len(centers)
        for local_idx, (kind, cx, cy, area) in enumerate(centers):
            patch_id = f"{stem}_{kind}_{local_idx:02d}"
            Image.fromarray(crop_fixed(rgb, cx, cy, args.patch_size, (255, 255, 255))).save(
                dirs["images"] / f"{patch_id}.jpg", quality=92
            )
            save_mask(dirs["target"] / f"{patch_id}.png", crop_fixed(gt, cx, cy, args.patch_size, 0))
            save_mask(dirs["sam2_box"] / f"{patch_id}.png", crop_fixed(provider, cx, cy, args.patch_size, 0))
            save_mask(dirs["sam2_point"] / f"{patch_id}.png", crop_fixed(original_point, cx, cy, args.patch_size, 0))
            save_mask(dirs["gap_roi"] / f"{patch_id}.png", crop_fixed(gt_gap, cx, cy, args.patch_size, 0))
            save_mask(dirs["thin_roi"] / f"{patch_id}.png", crop_fixed(gt_thin, cx, cy, args.patch_size, 0))
            patch_rows.append(
                {
                    "patch_id": patch_id,
                    "stem": stem,
                    "split": row["split"],
                    "kind": kind,
                    "center_x": str(cx),
                    "center_y": str(cy),
                    "source_component_area": str(area),
                    "patch_size": str(args.patch_size),
                    "image_path": f"images/{patch_id}.jpg",
                    "target_mask": f"masks/target/{patch_id}.png",
                    "sam2_point_mask": f"masks/sam2_point/{patch_id}.png",
                    "sam2_box_mask": f"masks/sam2_box/{patch_id}.png",
                    "gap_roi_mask": f"masks/gap_roi/{patch_id}.png",
                    "thin_roi_mask": f"masks/thin_roi/{patch_id}.png",
                    "provider_name": args.provider_name,
                    "point_source": args.point_source,
                    "provider_index": "",
                    "patch_proposal": "provider_only_rgb_anchor",
                }
            )
            per_kind[kind] = per_kind.get(kind, 0) + 1
            per_split[row["split"]] = per_split.get(row["split"], 0) + 1

    write_rows(full_out / "manifest.csv", full_rows)
    write_rows(patch_out / "manifest.csv", patch_rows)
    summary = {
        "provider_name": args.provider_name,
        "point_source": args.point_source,
        "full_package": str(args.full_package),
        "provider_mask_dir": str(args.provider_mask_dir) if args.provider_mask_dir else None,
        "provider_mask_key": args.provider_mask_key,
        "out": str(args.out),
        "patch_size": args.patch_size,
        "seed": args.seed,
        "splits": sorted(requested_splits) if requested_splits else "all",
        "proposal_uses_gt": False,
        "gt_usage": "GT/reference masks are cropped for supervision/evaluation only, never for choosing patch centers.",
        "source_images": len(rows),
        "full_rows": len(full_rows),
        "patch_rows": len(patch_rows),
        "patches_per_image_mean": sum(patches_per_stem.values()) / max(len(patches_per_stem), 1),
        "patches_per_image_min": min(patches_per_stem.values()) if patches_per_stem else 0,
        "patches_per_image_max": max(patches_per_stem.values()) if patches_per_stem else 0,
        "per_kind": per_kind,
        "per_split": per_split,
        "candidate_sources": [
            "provider_gap_risk",
            "provider_boundary",
            "rgb_edge_near_anchor",
            "rgb_edge_outside_band",
            "provider_bbox_grid",
            "image_grid",
            "stable_body_provider",
            "stable_background_provider",
        ],
    }
    (args.out / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
