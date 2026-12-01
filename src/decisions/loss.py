"""Calibrated System One decision losses (CE + Brier + Symmetry JS + Vocab Mass Anchor)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def candidate_decision_loss(
    full_last_logits: torch.Tensor,
    option_token_ids: list[int],
    target_index: int | None = None,
    soft_targets: list[float] | None = None,
    brier_weight: float = 1.0,
    vocab_anchor_weight: float = 0.05,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute calibrated decision loss on the final-position logits of one example.

    Args:
        full_last_logits: Tensor of shape (V,) from the model's final token position.
        option_token_ids: List of K single-token IDs for the valid options.
        target_index: Ground-truth option index in [0, K-1] (used if soft_targets is None).
        soft_targets: Optional calibrated target probability vector of length K.
        brier_weight: Weight on the proper Brier scoring rule sum_k (p_k - y_k)^2.
        vocab_anchor_weight: Small weight encouraging full-vocab probability mass to stay
            on the valid option tokens so standard inference servers also read clean logits.
        label_smoothing: Optional mild label smoothing when hard targets are used.
    """
    device = full_last_logits.device
    logits_fp32 = full_last_logits.float()
    idx_tensor = torch.tensor(option_token_ids, dtype=torch.long, device=device)
    cand_logits = logits_fp32.index_select(0, idx_tensor)  # (K,)
    cand_log_probs = F.log_softmax(cand_logits, dim=-1)
    cand_probs = torch.exp(cand_log_probs)
    k = len(option_token_ids)

    if soft_targets is not None:
        y = torch.tensor(soft_targets, dtype=torch.float32, device=device)
        y = y / y.sum().clamp_min(1e-8)
    else:
        if target_index is None:
            raise ValueError("Either target_index or soft_targets must be provided")
        y = torch.zeros(k, dtype=torch.float32, device=device)
        if label_smoothing > 0.0 and k > 1:
            y.fill_(label_smoothing / (k - 1))
            y[target_index] = 1.0 - label_smoothing
        else:
            y[target_index] = 1.0

    ce_loss = -(y * cand_log_probs).sum()
    brier_loss = ((cand_probs - y) ** 2).sum()

    # Full-vocab mass on valid options: -log(sum_{id in options} P_vocab(id))
    vocab_lse = torch.logsumexp(logits_fp32, dim=-1)
    options_lse = torch.logsumexp(cand_logits, dim=-1)
    anchor_loss = (vocab_lse - options_lse).clamp_min(0.0)

    total = ce_loss + brier_weight * brier_loss + vocab_anchor_weight * anchor_loss
    metrics = {
        "loss": float(total.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "brier": float(brier_loss.detach().item()),
        "anchor": float(anchor_loss.detach().item()),
        "valid_mass": float(torch.exp(-anchor_loss.detach()).item()),
    }
    return total, metrics


def symmetry_js_loss(
    cand_logits_a: torch.Tensor,
    cand_logits_b: torch.Tensor,
    perm_b_to_a: list[int],
) -> torch.Tensor:
    """Symmetric Jensen-Shannon divergence between aligned option distributions.

    perm_b_to_a[new_i] == orig_i means option new_i in B corresponds to option orig_i in A.
    """
    device = cand_logits_a.device
    p_a = F.softmax(cand_logits_a.float(), dim=-1).clamp_min(1e-7)
    p_b_raw = F.softmax(cand_logits_b.float(), dim=-1).clamp_min(1e-7)

    # Scatter p_b into A's option order
    inv_order = [0] * len(perm_b_to_a)
    for new_i, orig_i in enumerate(perm_b_to_a):
        inv_order[orig_i] = new_i
    inv_idx = torch.tensor(inv_order, dtype=torch.long, device=device)
    p_b = p_b_raw.index_select(0, inv_idx)

    m = 0.5 * (p_a + p_b)
    kl_a = (p_a * (torch.log(p_a) - torch.log(m))).sum()
    kl_b = (p_b * (torch.log(p_b) - torch.log(m))).sum()
    return 0.5 * (kl_a + kl_b)


def symmetry_group_loss(
    cand_logits_list: list[torch.Tensor],
    perms_to_canon: list[list[int]],
    margin_spread_weight: float = 0.5,
) -> torch.Tensor:
    """Multi-form AA-Symmetry loss: generalized JS divergence + margin-spread penalty across M forms.

    perms_to_canon[m][new_i] == canon_i aligns form m's option index new_i back to canonical index canon_i.
    Directly targets AA-Symmetry v1.1 (zero-on-flip across all forms + 1 - margin spread).
    """
    if len(cand_logits_list) < 2:
        return cand_logits_list[0].new_zeros(())
    device = cand_logits_list[0].device
    aligned_ps: list[torch.Tensor] = []
    margins: list[torch.Tensor] = []
    for cand_logits, perm in zip(cand_logits_list, perms_to_canon):
        p_raw = F.softmax(cand_logits.float(), dim=-1).clamp_min(1e-7)
        inv_order = [0] * len(perm)
        for new_i, canon_i in enumerate(perm):
            inv_order[canon_i] = new_i
        inv_idx = torch.tensor(inv_order, dtype=torch.long, device=device)
        p_al = p_raw.index_select(0, inv_idx)
        aligned_ps.append(p_al)
        if p_al.numel() >= 2:
            top2 = torch.topk(p_al, k=2).values
            margins.append(top2[0] - top2[1])
        else:
            margins.append(p_al[0])

    stacked = torch.stack(aligned_ps, dim=0)  # (M, K)
    mean_p = stacked.mean(dim=0).clamp_min(1e-7)
    h_mean = -(mean_p * torch.log(mean_p)).sum()
    h_each = -(stacked * torch.log(stacked)).sum(dim=-1).mean()
    js = (h_mean - h_each).clamp_min(0.0)

    if margin_spread_weight > 0.0 and len(margins) >= 2:
        m_stack = torch.stack(margins, dim=0)
        spread = m_stack.max() - m_stack.min()
        return js + margin_spread_weight * (spread ** 2)
    return js


def ordinal_cdf_loss(
    cand_logits: torch.Tensor,
    target_probs: torch.Tensor,
) -> torch.Tensor:
    """Squared Earth Mover's Distance (CDF L2) loss for ordered `score` decisions.

    Penalizes distant score errors (e.g. predicting 0 when gold is 3) quadratically more
    than adjacent errors (2 vs 3), normalized by (K - 1) so magnitude matches Brier/CE.
    """
    k = cand_logits.numel()
    if k < 3:
        return cand_logits.new_zeros(())
    p = F.softmax(cand_logits.float(), dim=-1)
    y = target_probs.float()
    cdf_p = torch.cumsum(p, dim=-1)[:-1]
    cdf_y = torch.cumsum(y, dim=-1)[:-1]
    return ((cdf_p - cdf_y) ** 2).mean()
