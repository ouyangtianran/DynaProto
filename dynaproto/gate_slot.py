from typing import Optional

import torch


@torch.no_grad()
def _normalize_slot_attn(slots_attns_tokens: torch.Tensor) -> torch.Tensor:
    m = slots_attns_tokens.detach()
    return m / (m.sum(dim=-1, keepdim=True) + 1e-06)


@torch.no_grad()
def _compute_slot_quality_from_normalized(m: torch.Tensor) -> torch.Tensor:
    b, _, k = m.shape
    winners = m.argmax(dim=-1)
    win_weight = m.gather(-1, winners.unsqueeze(-1)).squeeze(-1)
    sum_win = torch.zeros(b, k, device=m.device, dtype=m.dtype)
    sum_tot = m.sum(dim=1)
    sum_win.scatter_add_(1, winners, win_weight)
    return sum_win / (sum_tot + 1e-06)


@torch.no_grad()
def compute_slot_quality(slots_attns_tokens: torch.Tensor) -> torch.Tensor:
    """Compute winner-competition slot quality q_k for [B, L, K] attentions."""
    return _compute_slot_quality_from_normalized(_normalize_slot_attn(slots_attns_tokens))


@torch.no_grad()
def build_slot_gate(
    slots_attns_tokens: torch.Tensor,
    rho: float = 0.8,
    tau: float = 0.5,
    k_min: int = 2,
    eps: float = 0.001,
    novelty_alpha: Optional[float] = None,
) -> torch.Tensor:
    """Select slots by winner-competition quality until token coverage reaches rho."""
    m = _normalize_slot_attn(slots_attns_tokens)
    b, n_tokens, k = m.shape
    q = _compute_slot_quality_from_normalized(m)
    scores = q
    gate = torch.full((b, k), eps, device=m.device, dtype=m.dtype)
    for batch_idx in range(b):
        score_b = scores[batch_idx]
        m_b = m[batch_idx]
        order = torch.argsort(score_b, descending=True)
        active_mask = torch.zeros(k, dtype=torch.bool, device=m.device)
        keep = max(k_min, 1)
        active_mask[order[:keep]] = True

        def coverage(mask: torch.Tensor, slot_attn=m_b) -> torch.Tensor:
            if mask.any():
                covered_mass = slot_attn[:, mask].sum(dim=1)
            else:
                covered_mass = torch.zeros(n_tokens, device=slot_attn.device, dtype=slot_attn.dtype)
            return covered_mass >= tau

        covered = coverage(active_mask)
        cov = covered.float().mean().item()
        idx = keep
        while cov < rho and idx < k:
            slot_idx = int(order[idx])
            idx += 1
            if active_mask[slot_idx]:
                continue
            if novelty_alpha is not None:
                denom = m_b[:, slot_idx].sum()
                if denom <= 1e-06:
                    continue
                covered_mass = m_b[covered, slot_idx].sum()
                frac_covered = (covered_mass / (denom + 1e-06)).item()
                novelty_ratio = 1.0 - frac_covered
                if novelty_ratio < float(novelty_alpha):
                    continue
            active_mask[slot_idx] = True
            covered = coverage(active_mask)
            cov = covered.float().mean().item()
        gate[batch_idx, active_mask] = 1.0
    return gate
