

from __future__ import annotations

import torch
import torch.nn.functional as F


def combine_gated_residual_logits(
    logits: torch.Tensor,
    anchor: torch.Tensor,
    add_roi: torch.Tensor,
    remove_roi: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    if logits.shape[1] != 4:
        raise ValueError(f"Expected four output channels, got {logits.shape}")
    add_prob = torch.sigmoid(logits[:, 0:1])
    remove_prob = torch.sigmoid(logits[:, 1:2])
    add_gate = torch.sigmoid(logits[:, 2:3])
    remove_gate = torch.sigmoid(logits[:, 3:4])
    anchor = (anchor > 0.5).float()
    add_action = add_prob * add_gate * add_roi * (1.0 - anchor)
    remove_action = remove_prob * remove_gate * remove_roi * anchor
    final = anchor * (1.0 - remove_action) + (1.0 - anchor) * add_action
    parts = {
        "add_prob": add_prob,
        "remove_prob": remove_prob,
        "add_gate": add_gate,
        "remove_gate": remove_gate,
        "add_action": add_action,
        "remove_action": remove_action,
    }
    return final.clamp(1e-5, 1.0 - 1e-5), parts


def dice_loss_prob(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dim=dims)
    den = prob.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def weighted_bce_prob(prob: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy(prob, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def balanced_masked_bce_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    max_pos_weight: float = 20.0,
) -> torch.Tensor:
    mask = (mask > 0).float()
    target = target.float()
    pos = (target * mask).sum()
    neg = ((1.0 - target) * mask).sum()
    pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, max_pos_weight)
    weight = torch.where(target > 0.5, pos_weight, torch.ones_like(target))
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weighted = loss * weight * mask
    return weighted.sum() / (weight * mask).sum().clamp_min(1.0)


def gated_residual_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    anchor: torch.Tensor,
    add_roi: torch.Tensor,
    remove_roi: torch.Tensor,
    gap_supervision: torch.Tensor,
    target_boundary: torch.Tensor,
    target_thin: torch.Tensor,
    add_target: torch.Tensor,
    remove_target: torch.Tensor,
    boundary_weight: float = 1.2,
    thin_weight: float = 1.6,
    gap_weight: float = 1.0,
    residual_weight: float = 0.45,
    gate_weight: float = 0.35,
    anchor_weight: float = 0.08,
    budget_weight: float = 0.02,
    fn_region_weight: float = 0.0,
    fp_region_weight: float = 0.0,
    error_region_boundary_boost: float = 0.75,
    error_region_thin_boost: float = 2.0,
    error_region_gap_boost: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    final, parts = combine_gated_residual_logits(logits, anchor, add_roi, remove_roi)
    pixel_weight = 1.0 + boundary_weight * target_boundary + thin_weight * target_thin
    mask_loss = weighted_bce_prob(final, target, pixel_weight) + dice_loss_prob(final, target)

    gap_bg = gap_supervision * (1.0 - target)
    gap_loss = (final * gap_bg).sum() / gap_bg.sum().clamp_min(1.0)

    add_logit = logits[:, 0:1]
    remove_logit = logits[:, 1:2]
    add_gate_logit = logits[:, 2:3]
    remove_gate_logit = logits[:, 3:4]
    add_mask = torch.maximum(add_roi, add_target)
    remove_mask = torch.maximum(remove_roi, remove_target)

    add_loss = balanced_masked_bce_logits(add_logit, add_target, add_mask)
    remove_loss = balanced_masked_bce_logits(remove_logit, remove_target, remove_mask)
    add_gate_loss = balanced_masked_bce_logits(add_gate_logit, add_target, add_mask)
    remove_gate_loss = balanced_masked_bce_logits(remove_gate_logit, remove_target, remove_mask)

    stable = (torch.abs(target - anchor) < 0.5).float()
    stable_weight = stable * (1.0 + 0.5 * target_boundary + 0.5 * target_thin)
    anchor_loss = (torch.abs(final - anchor) * stable_weight).sum() / stable_weight.sum().clamp_min(1.0)

    add_budget = parts["add_action"].sum() / ((add_roi * (1.0 - anchor)).sum().clamp_min(1.0))
    remove_budget = parts["remove_action"].sum() / ((remove_roi * anchor).sum().clamp_min(1.0))
    budget_loss = add_budget + remove_budget

    fn_priority = torch.maximum(add_target, torch.maximum(target_thin, 0.5 * target_boundary)) * target
    fn_weight = fn_priority * (
        1.0
        + error_region_boundary_boost * target_boundary
        + error_region_thin_boost * target_thin
        + add_target
    )
    fn_region_loss = weighted_bce_prob(final, target, fn_weight)

    fp_priority = (1.0 - target) * torch.maximum(
        remove_target,
        torch.maximum(gap_supervision, 0.25 * target_boundary * anchor),
    )
    fp_weight = fp_priority * (
        1.0
        + error_region_boundary_boost * target_boundary
        + error_region_gap_boost * gap_supervision
        + remove_target
    )
    fp_region_loss = weighted_bce_prob(final, target, fp_weight)

    total = (
        mask_loss
        + gap_weight * gap_loss
        + residual_weight * (add_loss + remove_loss)
        + gate_weight * (add_gate_loss + remove_gate_loss)
        + anchor_weight * anchor_loss
        + budget_weight * budget_loss
        + fn_region_weight * fn_region_loss
        + fp_region_weight * fp_region_loss
    )
    loss_parts = {
        "mask_loss": mask_loss.detach(),
        "gap_loss": gap_loss.detach(),
        "add_loss": add_loss.detach(),
        "remove_loss": remove_loss.detach(),
        "add_gate_loss": add_gate_loss.detach(),
        "remove_gate_loss": remove_gate_loss.detach(),
        "anchor_loss": anchor_loss.detach(),
        "budget_loss": budget_loss.detach(),
        "fn_region_loss": fn_region_loss.detach(),
        "fp_region_loss": fp_region_loss.detach(),
    }
    return total, loss_parts
