

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dataset_patch_v2_4_provider import ConservativeProviderPatchDataset
from .losses_v2_4 import combine_conservative_residual_logits
from .model import build_refiner_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-split", default="test_random31")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--add-threshold", type=float, required=True)
    parser.add_argument("--remove-threshold", type=float, required=True)
    parser.add_argument("--stage-name", required=True)
    return parser.parse_args()


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(path)


def save_heat(path: Path, heat: np.ndarray) -> None:
    Image.fromarray(np.clip(heat * 255.0, 0, 255).astype(np.uint8)).save(path)


def main() -> None:
    args = parse_args()
    pred_dir = args.out / "predictions"
    add_dir = args.out / "add_action"
    remove_dir = args.out / "remove_action"
    preserve_dir = args.out / "preserve_gate"
    for path in [pred_dir, add_dir, remove_dir, preserve_dir]:
        path.mkdir(parents=True, exist_ok=True)

    ds = ConservativeProviderPatchDataset(args.manifest, image_size=args.image_size, split=args.eval_split, provider=args.provider)
    if len(ds) == 0:
        raise RuntimeError(f"No rows selected for eval_split={args.eval_split}, provider={args.provider}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    sample = ds[0]["x"]
    assert isinstance(sample, torch.Tensor)
    model = build_refiner_model(
        in_channels=int(ckpt.get("in_channels", sample.shape[0])),
        base_channels=int(ckpt.get("base_channels", 48)),
        out_channels=int(ckpt.get("out_channels", 5)),
        model_variant=str(ckpt.get("model_variant", "tiny_unet")),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows: list[dict[str, str]] = []
    with torch.no_grad():
        for idx, row in enumerate(ds.rows):
            item = ds[idx]
            x = item["x"].unsqueeze(0).to(device)
            anchor_t = item["anchor"].unsqueeze(0).to(device)
            add_roi = item["add_roi"].unsqueeze(0).to(device)
            remove_roi = item["remove_roi"].unsqueeze(0).to(device)
            _, parts = combine_conservative_residual_logits(model(x), anchor_t, add_roi, remove_roi)

            anchor = (anchor_t[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
            add_action = parts["add_action"][0, 0].cpu().numpy()
            remove_action = parts["remove_action"][0, 0].cpu().numpy()
            preserve_gate = parts["preserve_gate"][0, 0].cpu().numpy()
            pred = anchor.copy()
            pred[add_action >= args.add_threshold] = 1
            pred[remove_action >= args.remove_threshold] = 0

            patch_id = row["patch_id"]
            save_mask(pred_dir / f"{patch_id}_{args.stage_name}.png", pred)
            save_heat(add_dir / f"{patch_id}_add_action.png", add_action)
            save_heat(remove_dir / f"{patch_id}_remove_action.png", remove_action)
            save_heat(preserve_dir / f"{patch_id}_preserve_gate.png", preserve_gate)
            rows.append(
                {
                    "index": str(idx),
                    "patch_id": patch_id,
                    "stem": row["stem"],
                    "split": row["split"],
                    "kind": row["kind"],
                    "provider_name": row.get("provider_name", ""),
                    "stage": args.stage_name,
                    "add_threshold": f"{args.add_threshold:.4f}",
                    "remove_threshold": f"{args.remove_threshold:.4f}",
                    "prediction_path": f"predictions/{patch_id}_{args.stage_name}.png",
                    "add_action_path": f"add_action/{patch_id}_add_action.png",
                    "remove_action_path": f"remove_action/{patch_id}_remove_action.png",
                    "preserve_gate_path": f"preserve_gate/{patch_id}_preserve_gate.png",
                }
            )

    with (args.out / "prediction_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
