

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset_patch_v2_4_provider import ConservativeProviderPatchDataset
from .losses_v2_4 import conservative_residual_loss
from .model import build_refiner_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-split", default="train_random95")
    parser.add_argument("--val-split", default="val_random31")
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=48)
    parser.add_argument(
        "--model-variant",
        choices=[
            "tiny_unet",
            "two_stream_unet",
            "se_unet",
            "cbam_unet",
            "boundary_gate_unet",
            "swin_unet",
            "swin_unet_input_se",
            "transunet",
            "transunet_input_se",
        ],
        default="tiny_unet",
    )
    parser.add_argument("--boundary-weight", type=float, default=1.2)
    parser.add_argument("--thin-weight", type=float, default=1.8)
    parser.add_argument("--gap-weight", type=float, default=1.15)
    parser.add_argument("--residual-weight", type=float, default=0.45)
    parser.add_argument("--gate-weight", type=float, default=0.35)
    parser.add_argument("--preserve-weight", type=float, default=0.40)
    parser.add_argument("--anchor-weight", type=float, default=0.12)
    parser.add_argument("--budget-weight", type=float, default=0.04)
    parser.add_argument(
        "--fn-region-weight",
        type=float,
        default=0.0,
        help="Extra loss weight on target-positive missing/thin/boundary regions; default 0 preserves v2.4 behavior.",
    )
    parser.add_argument(
        "--fp-region-weight",
        type=float,
        default=0.0,
        help="Extra loss weight on anchor-positive or gap/background false-positive regions; default 0 preserves v2.4 behavior.",
    )
    parser.add_argument("--error-region-boundary-boost", type=float, default=0.75)
    parser.add_argument("--error-region-thin-boost", type=float, default=2.0)
    parser.add_argument("--error-region-gap-boost", type=float, default=1.0)
    parser.add_argument(
        "--cue-dropout-prob",
        type=float,
        default=0.0,
        help="Per-sample probability of zeroing non-RGB cue channels during training to reduce mask shortcut reliance.",
    )
    parser.add_argument("--seed", type=int, default=20260510)
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(batch: dict[str, torch.Tensor | list[str]], device: torch.device) -> dict[str, torch.Tensor | list[str]]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def make_sampler(ds: ConservativeProviderPatchDataset) -> WeightedRandomSampler:
    weights_by_kind = {
        "fp_gap": 2.1,
        "fn_thin": 2.0,
        "boundary_error": 1.5,
        "stable_body": 0.8,
        "stable_background": 0.9,
    }
    weights_by_provider = {
        "sam2_box": 1.0,
        "yolo_all_sam2_large": 1.0,
        "sam3_gtbox": 1.15,
    }
    weights = [
        weights_by_kind.get(str(row["kind"]), 1.0) * weights_by_provider.get(str(row.get("provider_name", "sam2_box")), 1.0)
        for row in ds.rows
    ]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def compute_loss(model: torch.nn.Module, batch: dict[str, torch.Tensor], args: argparse.Namespace) -> torch.Tensor:
    logits = model(batch["x"])
    with torch.cuda.amp.autocast(enabled=False):
        loss, _ = conservative_residual_loss(
            logits=logits.float(),
            target=batch["target"].float(),
            anchor=batch["anchor"].float(),
            add_roi=batch["add_roi"].float(),
            remove_roi=batch["remove_roi"].float(),
            gap_supervision=batch["gap_supervision"].float(),
            target_boundary=batch["target_boundary"].float(),
            target_thin=batch["target_thin"].float(),
            add_target=batch["add_target"].float(),
            remove_target=batch["remove_target"].float(),
            provider_index=batch["provider_index"].long(),
            boundary_weight=args.boundary_weight,
            thin_weight=args.thin_weight,
            gap_weight=args.gap_weight,
            residual_weight=args.residual_weight,
            gate_weight=args.gate_weight,
            preserve_weight=args.preserve_weight,
            anchor_weight=args.anchor_weight,
            budget_weight=args.budget_weight,
            fn_region_weight=args.fn_region_weight,
            fp_region_weight=args.fp_region_weight,
            error_region_boundary_boost=args.error_region_boundary_boost,
            error_region_thin_boost=args.error_region_thin_boost,
            error_region_gap_boost=args.error_region_gap_boost,
        )
    return loss


def apply_cue_dropout(x: torch.Tensor, prob: float) -> torch.Tensor:

    if prob <= 0.0 or x.shape[1] <= 14:
        return x
    keep = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) >= prob).to(dtype=x.dtype)
    out = x.clone()
    out[:, 3:14, :, :] = out[:, 3:14, :, :] * keep
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    serializable_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    train_ds = ConservativeProviderPatchDataset(args.manifest, image_size=args.image_size, split=args.train_split)
    val_ds = ConservativeProviderPatchDataset(args.manifest, image_size=args.image_size, split=args.val_split)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Bad split sizes: train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=make_sampler(train_ds),
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = train_ds[0]["x"]
    assert isinstance(sample, torch.Tensor)
    model = build_refiner_model(
        in_channels=sample.shape[0],
        base_channels=args.base_channels,
        out_channels=5,
        model_variant=args.model_variant,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    (args.out / "train_config.json").write_text(
        json.dumps(
            {
                "method": "patch_provider_conservative_refiner_v2_4",
                "train_size": len(train_ds),
                "val_size": len(val_ds),
                "in_channels": int(sample.shape[0]),
                "out_channels": 5,
                "model_variant": args.model_variant,
                "args": serializable_args,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for batch in train_loader:
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            if args.cue_dropout_prob > 0.0:
                batch["x"] = apply_cue_dropout(batch["x"], args.cue_dropout_prob)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                loss = compute_loss(model, batch, args)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            bs = batch["x"].shape[0]
            train_total += float(loss.detach().cpu()) * bs
            train_count += bs
        scheduler.step()

        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = to_device(batch, device)
                with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                    loss = compute_loss(model, batch, args)
                bs = batch["x"].shape[0]
                val_total += float(loss.detach().cpu()) * bs
                val_count += bs
        train_loss = train_total / max(1, train_count)
        val_loss = val_total / max(1, val_count)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={scheduler.get_last_lr()[0]:.8f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "in_channels": int(sample.shape[0]),
                    "out_channels": 5,
                    "base_channels": args.base_channels,
                    "model_variant": args.model_variant,
                    "image_size": args.image_size,
                    "method": "patch_provider_conservative_refiner_v2_4",
                    "args": serializable_args,
                },
                args.out / "best.pt",
            )


if __name__ == "__main__":
    main()
