                      


from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image


METRICS = ["iou", "dice", "precision", "recall", "boundary_iou", "thin_recall", "gap_fill_v2", "fp_over_gt", "fn_over_gt"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-root", type=Path, required=True)
    parser.add_argument("--full-package", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--stage-name", required=True)
    parser.add_argument("--split", default="test_random31")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if size is not None and img.size != size:
        img = img.resize(size, Image.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


def disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def boundary_band(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    return ((cv2.dilate(binary, disk(radius)) - cv2.erode(binary, disk(radius))) > 0).astype(np.uint8)


def thin_region(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, disk(radius))
    band = boundary_band(binary, radius)
    return (((binary > 0) & ((opened == 0) | (band > 0)))).astype(np.uint8)


def gap_roi(gt: np.ndarray) -> np.ndarray:
    out = np.zeros_like(gt, dtype=np.uint8)
    for radius in (5, 9, 15):
        closed = cv2.morphologyEx(gt.astype(np.uint8), cv2.MORPH_CLOSE, disk(radius))
        out[(closed > 0) & (gt == 0)] = 1
    contours, hierarchy = cv2.findContours(gt.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx, item in enumerate(hierarchy[0]):
            if item[3] != -1:
                cv2.drawContours(out, contours, idx, 1, thickness=-1)
    return out.astype(np.uint8)


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    gap = gap_roi(gt)
    thin = thin_region(gt)
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    b_radius = max(2, int(round(math.hypot(*gt.shape) * 0.003)))
    gt_b = boundary_band(gt, b_radius)
    pr_b = boundary_band(pred, b_radius)
    gap_bg = ((gap == 1) & (gt == 0)).astype(np.uint8)
    return {
        "iou": safe_div(tp, tp + fp + fn),
        "dice": safe_div(2 * tp, pred_sum + gt_sum),
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "boundary_iou": safe_div(int(((gt_b == 1) & (pr_b == 1)).sum()), int(((gt_b == 1) | (pr_b == 1)).sum())),
        "thin_recall": safe_div(int(((pred == 1) & (thin == 1) & (gt == 1)).sum()), int(((thin == 1) & (gt == 1)).sum())),
        "gap_fill_v2": safe_div(int(((pred == 1) & (gap_bg == 1)).sum()), int(gap_bg.sum())),
        "fp_over_gt": safe_div(fp, gt_sum),
        "fn_over_gt": safe_div(fn, gt_sum),
    }


def paste_region(full_shape: tuple[int, int], cx: int, cy: int, patch_size: int) -> tuple[slice, slice, slice, slice]:
    h, w = full_shape
    x0 = cx - patch_size // 2
    y0 = cy - patch_size // 2
    x1 = x0 + patch_size
    y1 = y0 + patch_size
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x1)
    src_y1 = min(h, y1)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    return (
        slice(src_y0, src_y1),
        slice(src_x0, src_x1),
        slice(dst_y0, dst_y0 + (src_y1 - src_y0)),
        slice(dst_x0, dst_x0 + (src_x1 - src_x0)),
    )


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for stage in sorted({r["stage"] for r in rows}):
        stage_rows = [r for r in rows if r["stage"] == stage]
        row = {"split": stage_rows[0]["split"], "stage": stage, "n": str(len(stage_rows))}
        for metric in METRICS:
            vals = [float(r[metric]) for r in stage_rows]
            row[f"{metric}_mean"] = f"{mean(vals):.6f}"
            row[f"{metric}_median"] = f"{median(vals):.6f}"
        out.append(row)
    return out


def main() -> None:
    args = parse_args()
    pred_dir = args.prediction_dir / "predictions"
    args.out.mkdir(parents=True, exist_ok=True)
    mask_out = args.out / "reconstructed_masks"
    mask_out.mkdir(parents=True, exist_ok=True)

    full_rows = {row["stem"]: row for row in read_rows(args.full_package / "manifest.csv") if row["split"] == args.split}
    patch_rows_by_stem: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_rows(args.patch_root / "manifest.csv"):
        if row["split"] == args.split:
            patch_rows_by_stem[row["stem"]].append(row)

    metric_rows: list[dict[str, str]] = []
    reconstruct_rows: list[dict[str, str]] = []
    for stem, full_row in sorted(full_rows.items()):
        image_path = args.full_package / full_row["image_path"]
        image_size = Image.open(image_path).size
        gt = read_mask(args.full_package / full_row["corrected_mask"], image_size)
        box = read_mask(args.full_package / full_row["sam2_box_mask"], image_size)
        vote_sum = box.astype(np.float32).copy()
        vote_count = np.ones_like(vote_sum, dtype=np.float32)
        used_patches = 0
        for patch_row in patch_rows_by_stem.get(stem, []):
            patch_id = patch_row["patch_id"]
            pred_path = pred_dir / f"{patch_id}_{args.stage_name}.png"
            if not pred_path.exists():
                continue
            cx = int(patch_row["center_x"])
            cy = int(patch_row["center_y"])
            patch_size = int(patch_row["patch_size"])
            pred_patch = read_mask(pred_path, (patch_size, patch_size))
            fy, fx, py, px = paste_region(gt.shape, cx, cy, patch_size)
            vote_sum[fy, fx] += pred_patch[py, px]
            vote_count[fy, fx] += 1.0
            used_patches += 1
        reconstructed = (vote_sum / np.maximum(vote_count, 1.0) >= 0.5).astype(np.uint8)
        Image.fromarray(reconstructed * 255).save(mask_out / f"{stem}_{args.stage_name}.png")
        reconstruct_rows.append(
            {
                "stem": stem,
                "split": full_row["split"],
                "stage": args.stage_name,
                "used_patches": str(used_patches),
                "prediction_path": f"reconstructed_masks/{stem}_{args.stage_name}.png",
            }
        )
        for stage, pred in [("sam2_box", box), (args.stage_name, reconstructed)]:
            met = metrics(pred, gt)
            metric_rows.append({"stem": stem, "split": full_row["split"], "stage": stage, **{k: f"{v:.8f}" for k, v in met.items()}})

    summary = summarize(metric_rows)
    write_csv(args.out / "per_image_metrics.csv", metric_rows)
    write_csv(args.out / "metrics_summary.csv", summary)
    write_csv(args.out / "reconstruction_manifest.csv", reconstruct_rows)
    (args.out / "build_summary.json").write_text(
        json.dumps(
            {
                "patch_root": str(args.patch_root),
                "full_package": str(args.full_package),
                "prediction_dir": str(args.prediction_dir),
                "stage_name": args.stage_name,
                "split": args.split,
                "images": len(full_rows),
                "reconstructed": len(reconstruct_rows),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for row in summary:
        print(row["stage"], "n=", row["n"], "iou=", row["iou_mean"], "biou=", row["boundary_iou_mean"], "thin=", row["thin_recall_mean"], "gap=", row["gap_fill_v2_mean"])


if __name__ == "__main__":
    main()
