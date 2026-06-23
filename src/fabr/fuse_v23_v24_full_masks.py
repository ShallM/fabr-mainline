                      


from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)


METRICS = ["iou", "dice", "precision", "recall", "boundary_iou", "thin_recall", "gap_fill_v2", "fp_over_gt", "fn_over_gt"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-package", type=Path, required=True)
    parser.add_argument("--v23-dir", type=Path, required=True)
    parser.add_argument("--v23-stage", required=True)
    parser.add_argument("--v24-dir", type=Path, required=True)
    parser.add_argument("--v24-stage", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--split", default="test_random31")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--near-radii", default="8,12,18,24,32")
    parser.add_argument("--gap-modes", default="keep_v24,suppress_anchor_gap")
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


def anchor_gap_risk(anchor: np.ndarray) -> np.ndarray:
    out = np.zeros_like(anchor, dtype=np.uint8)
    for radius in (5, 9, 15):
        closed = cv2.morphologyEx(anchor.astype(np.uint8), cv2.MORPH_CLOSE, disk(radius))
        out[(closed > 0) & (anchor == 0)] = 1
    contours, hierarchy = cv2.findContours(anchor.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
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
        row = {"provider": stage_rows[0]["provider"], "split": stage_rows[0]["split"], "stage": stage, "n": str(len(stage_rows))}
        for metric in METRICS:
            vals = [float(r[metric]) for r in stage_rows]
            row[f"{metric}_mean"] = f"{mean(vals):.6f}"
            row[f"{metric}_median"] = f"{median(vals):.6f}"
        out.append(row)
    return out


def fuse(anchor: np.ndarray, v23: np.ndarray, v24: np.ndarray, radius: int, gap_mode: str) -> np.ndarray:
    fused = v24.copy()
    dist_to_anchor = cv2.distanceTransform((1 - anchor).astype(np.uint8), cv2.DIST_L2, 3)
    near_anchor = dist_to_anchor <= float(radius)
    candidate = ((v23 == 1) & (v24 == 0) & near_anchor).astype(np.uint8)
    if gap_mode == "suppress_anchor_gap":
        candidate[(anchor_gap_risk(anchor) == 1) & (v24 == 0)] = 0
    elif gap_mode != "keep_v24":
        raise ValueError(f"Unknown gap mode: {gap_mode}")
    fused[candidate == 1] = 1
    return fused.astype(np.uint8)


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mask_root = args.out / "masks"
    mask_root.mkdir(parents=True, exist_ok=True)
    radii = [int(x.strip()) for x in args.near_radii.split(",") if x.strip()]
    gap_modes = [x.strip() for x in args.gap_modes.split(",") if x.strip()]
    full_rows = [row for row in read_rows(args.full_package / "manifest.csv") if row["split"] == args.split]

    metric_rows: list[dict[str, str]] = []
    for row in full_rows:
        stem = row["stem"]
        image_size = Image.open(args.full_package / row["image_path"]).size
        gt = read_mask(args.full_package / row["corrected_mask"], image_size)
        anchor = read_mask(args.full_package / row["sam2_box_mask"], image_size)
        v23 = read_mask(args.v23_dir / f"{stem}_{args.v23_stage}.png", image_size)
        v24 = read_mask(args.v24_dir / f"{stem}_{args.v24_stage}.png", image_size)
        for stage, pred in [("anchor", anchor), ("v23", v23), ("v24", v24)]:
            met = metrics(pred, gt)
            metric_rows.append({"stem": stem, "provider": args.provider, "split": args.split, "stage": stage, **{k: f"{v:.8f}" for k, v in met.items()}})
        for radius in radii:
            for gap_mode in gap_modes:
                stage = f"v3_fuse_r{radius}_{gap_mode}"
                pred = fuse(anchor, v23, v24, radius=radius, gap_mode=gap_mode)
                out_dir = mask_root / stage
                out_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pred * 255).save(out_dir / f"{stem}_{stage}.png")
                met = metrics(pred, gt)
                metric_rows.append({"stem": stem, "provider": args.provider, "split": args.split, "stage": stage, **{k: f"{v:.8f}" for k, v in met.items()}})

    summary = summarize(metric_rows)
    write_csv(args.out / "per_image_metrics.csv", metric_rows)
    write_csv(args.out / "metrics_summary.csv", summary)
    (args.out / "build_summary.json").write_text(
        json.dumps(
            {
                "provider": args.provider,
                "split": args.split,
                "full_package": str(args.full_package),
                "v23_dir": str(args.v23_dir),
                "v23_stage": args.v23_stage,
                "v24_dir": str(args.v24_dir),
                "v24_stage": args.v24_stage,
                "radii": radii,
                "gap_modes": gap_modes,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for row in sorted(summary, key=lambda r: float(r["iou_mean"]), reverse=True)[:12]:
        print(row["stage"], "iou=", row["iou_mean"], "biou=", row["boundary_iou_mean"], "thin=", row["thin_recall_mean"], "gap=", row["gap_fill_v2_mean"])


if __name__ == "__main__":
    main()
