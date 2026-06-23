

from __future__ import annotations

import torch
import torch.nn.functional as F

from .losses_v2_2 import balanced_masked_bce_logits, dice_loss_prob, weighted_bce_prob


def provider_weights(provider_index: torch.Tensor, values: tuple[float, float, float]) -> torch.Tensor:
    table = torch.tensor(values, dtype=torch.float32, device=provider_index.device)
    return table[provider_index.long()].view(-1, 1, 1, 1)


def combine_conservative_residual_logits(
    logits: torch.Tensor,
    anchor: torch.Tensor,
    add_roi: torch.Tensor,
    remove_roi: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    if logits.shape[1] != 5:
        raise ValueError(f"Expected five output channels, got {logits.shape}")
    add_prob = torch.sigmoid(logits[:, 0:1])
    remove_prob = torch.sigmoid(logits[:, 1:2])
    add_gate = torch.sigmoid(logits[:, 2:3])
    remove_gate = torch.sigmoid(logits[:, 3:4])
    preserve_gate = torch.sigmoid(logits[:, 4:5])
    change_gate = 1.0 - preserve_gate
    anchor = (anchor > 0.5).float()
    add_action = add_prob * add_gate * change_gate * add_roi * (1.0 - anchor)
    remove_action = remove_prob * remove_gate * change_gate * remove_roi * anchor
    final = anchor * (1.0 - remove_action) + (1.0 - anchor) * add_action
    parts = {
        "add_prob": add_prob,
        "remove_prob": remove_prob,
        "add_gate": add_gate,
        "remove_gate": remove_gate,
        "preserve_gate": preserve_gate,
        "change_gate": change_gate,
        "add_action": add_action,
        "remove_action": remove_action,
    }
    return final.clamp(1e-5, 1.0 - 1e-5), parts


def weighted_mean_per_sample(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, value.ndim))
    per_sample = value.sum(dim=dims)
    return (per_sample * weight.view(-1)).mean()


def conservative_residual_loss(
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
    provider_index: torch.Tensor,
    boundary_weight: float = 1.2,
    thin_weight: float = 1.8,
    gap_weight: float = 1.15,
    residual_weight: float = 0.45,
    gate_weight: float = 0.35,
    preserve_weight: float = 0.40,
    anchor_weight: float = 0.12,
    budget_weight: float = 0.04,
    fn_region_weight: float = 0.0,
    fp_region_weight: float = 0.0,
    error_region_boundary_boost: float = 0.75,
    error_region_thin_boost: float = 2.0,
    error_region_gap_boost: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    final, parts = combine_conservative_residual_logits(logits, anchor, add_roi, remove_roi)
    anchor = (anchor > 0.5).float()
    target = target.float()

    pixel_weight = 1.0 + boundary_weight * target_boundary + thin_weight * target_thin
    mask_loss = weighted_bce_prob(final, target, pixel_weight) + dice_loss_prob(final, target)

    gap_bg = gap_supervision * (1.0 - target)
    gap_num = (final * gap_bg).sum(dim=(1, 2, 3))
    gap_den = gap_bg.sum(dim=(1, 2, 3)).clamp_min(1.0)
    gap_provider = provider_weights(provider_index, (1.0, 1.15, 1.65)).view(-1)
    gap_loss = (gap_num / gap_den * gap_provider).mean()

    add_logit = logits[:, 0:1]
    remove_logit = logits[:, 1:2]
    add_gate_logit = logits[:, 2:3]
    remove_gate_logit = logits[:, 3:4]
    preserve_logit = logits[:, 4:5]
    add_mask = torch.maximum(add_roi, add_target)
    remove_mask = torch.maximum(remove_roi, remove_target)

    add_loss = balanced_masked_bce_logits(add_logit, add_target, add_mask)
    remove_loss = balanced_masked_bce_logits(remove_logit, remove_target, remove_mask)
    add_gate_loss = balanced_masked_bce_logits(add_gate_logit, add_target, add_mask)
    remove_gate_loss = balanced_masked_bce_logits(remove_gate_logit, remove_target, remove_mask)

    stable = (torch.abs(target - anchor) < 0.5).float()
    change_target = 1.0 - stable
    preserve_provider = provider_weights(provider_index, (1.0, 1.7, 0.7))
    preserve_pixel_weight = preserve_provider * (1.0 + 1.5 * change_target + 0.5 * target_boundary + 0.5 * target_thin)
    preserve_loss = (
        F.binary_cross_entropy_with_logits(preserve_logit, stable, reduction="none") * preserve_pixel_weight
    ).sum() / preserve_pixel_weight.sum().clamp_min(1.0)

    stable_weight = preserve_provider * stable * (1.0 + 0.5 * target_boundary + 0.5 * target_thin)
    anchor_loss = (torch.abs(final - anchor) * stable_weight).sum() / stable_weight.sum().clamp_min(1.0)

    add_den = (add_roi * (1.0 - anchor)).sum(dim=(1, 2, 3)).clamp_min(1.0)
    remove_den = (remove_roi * anchor).sum(dim=(1, 2, 3)).clamp_min(1.0)
    add_budget = parts["add_action"].sum(dim=(1, 2, 3)) / add_den
    remove_budget = parts["remove_action"].sum(dim=(1, 2, 3)) / remove_den
    budget_provider = provider_weights(provider_index, (1.0, 1.8, 0.9)).view(-1)
    budget_loss = ((add_budget + remove_budget) * budget_provider).mean()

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
        + preserve_weight * preserve_loss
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
        "preserve_loss": preserve_loss.detach(),
        "anchor_loss": anchor_loss.detach(),
        "budget_loss": budget_loss.detach(),
        "fn_region_loss": fn_region_loss.detach(),
        "fp_region_loss": fp_region_loss.detach(),
    }
    return total, loss_parts
