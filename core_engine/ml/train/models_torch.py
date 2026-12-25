"""
PyTorch neural architectures for Phase 4 Auto-Sewing (`core_engine.ml.train.models_torch`):

1. `EdgeSeamGNN`:
   - AutoSew-inspired (WACV 2026) 5-layer cyclic-neighborhood GraphSAGE +
     intra/cross-panel edge attention over 24-D geometric interval features.
   - Computes the exact 8-D pairwise compatibility features `(Na, Nb, 8)` inside
     the graph, fuses them with symmetric GNN edge interaction embeddings, and
     applies differentiable log-domain Sinkhorn-Knopp Optimal Transport with a
     learnable dustbin slack row/column (`z`) and temperature (`tau`).
   - Exports cleanly to ONNX with 2 inputs `("edges_a": [Na, 24], "edges_b": [Nb, 24])`
     and 1 output `("seam_probs": [Na, Nb])` in `[0, 1]`, directly compatible with
     `OnnxSeamScorer` (`input_mode="edge_pair"`).

2. `PanelRoleNet`:
   - Compact residual MLP with baked-in feature standardization predicting
     calibrated probabilities over the 15 canonical garment panel roles from
     48-D pure-geometry panel descriptors.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pair_features_torch(
    edges_a: torch.Tensor,
    edges_b: torch.Tensor,
) -> torch.Tensor:
    """
    Differentiable PyTorch / ONNX-exportable equivalent of
    `core_engine.ml.features_24d.build_pair_feature_matrix`.

    Args:
        edges_a: `(Na, 24)` raw 24-D edge feature tensor.
        edges_b: `(Nb, 24)` raw 24-D edge feature tensor.

    Returns:
        `(Na, Nb, 8)` pairwise geometric compatibility feature tensor.
    """
    # Indices from core_engine.ml.features_24d.FEATURE_NAMES_24D:
    # 0: arc_length_mm, 4: chord_arc_tortuosity, 7: mid_tangent_cos,
    # 8: mid_tangent_sin, 11: mean_signed_curvature, 16: notch_count,
    # 17: first_notch_ratio, 18: last_notch_ratio, 22: interval_centroid_y_ratio
    len_a = edges_a[:, 0].unsqueeze(1)  # (Na, 1)
    len_b = edges_b[:, 0].unsqueeze(0)  # (1, Nb)
    max_len = torch.clamp(torch.maximum(len_a, len_b), min=1.0)
    length_diff_ratio = torch.abs(len_a - len_b) / max_len

    kappa_a = edges_a[:, 11].unsqueeze(1)
    kappa_b = edges_b[:, 11].unsqueeze(0)
    curvature_complementarity = torch.abs(kappa_a + kappa_b)
    curvature_abs_diff = torch.abs(torch.abs(kappa_a) - torch.abs(kappa_b))

    tort_a = edges_a[:, 4].unsqueeze(1)
    tort_b = edges_b[:, 4].unsqueeze(0)
    tortuosity_diff = torch.abs(tort_a - tort_b)

    nc_a = edges_a[:, 16].unsqueeze(1)
    nc_b = edges_b[:, 16].unsqueeze(0)
    notch_count_match = 1.0 / (1.0 + torch.abs(nc_a - nc_b))

    fn_a = edges_a[:, 17].unsqueeze(1)
    ln_a = edges_a[:, 18].unsqueeze(1)
    fn_b = edges_b[:, 17].unsqueeze(0)
    ln_b = edges_b[:, 18].unsqueeze(0)
    mirror_err = 0.5 * (
        torch.abs(fn_a - (1.0 - ln_b)) + torch.abs(ln_a - (1.0 - fn_b))
    )
    both_have = (nc_a > 0.5) & (nc_b > 0.5)
    neither_has = (nc_a <= 0.5) & (nc_b <= 0.5)
    aligned = torch.clamp(1.0 - mirror_err, 0.0, 1.0)
    half = torch.full_like(aligned, 0.5)
    zero = torch.zeros_like(aligned)
    mirrored_notch_alignment = torch.where(
        both_have, aligned, torch.where(neither_has, half, zero)
    )

    mc_a = edges_a[:, 7].unsqueeze(1)
    ms_a = edges_a[:, 8].unsqueeze(1)
    mc_b = edges_b[:, 7].unsqueeze(0)
    ms_b = edges_b[:, 8].unsqueeze(0)
    cos_sim = torch.clamp(mc_a * mc_b + ms_a * ms_b, -1.0, 1.0)

    cy_a = edges_a[:, 22].unsqueeze(1)
    cy_b = edges_b[:, 22].unsqueeze(0)
    centroid_y_diff = torch.abs(cy_a - cy_b)

    return torch.stack(
        [
            length_diff_ratio,
            curvature_complementarity,
            tortuosity_diff,
            notch_count_match,
            mirrored_notch_alignment,
            cos_sim,
            centroid_y_diff,
            curvature_abs_diff,
        ],
        dim=-1,
    )


def compute_pair_features_batched_torch(
    edges_a: torch.Tensor,
    edges_b: torch.Tensor,
) -> torch.Tensor:
    """Batched `(B, La, 24), (B, Lb, 24) -> (B, La, Lb, 8)` equivalent of `compute_pair_features_torch`."""
    len_a = edges_a[:, :, 0].unsqueeze(2)
    len_b = edges_b[:, :, 0].unsqueeze(1)
    max_len = torch.clamp(torch.maximum(len_a, len_b), min=1.0)
    length_diff_ratio = torch.abs(len_a - len_b) / max_len

    kappa_a = edges_a[:, :, 11].unsqueeze(2)
    kappa_b = edges_b[:, :, 11].unsqueeze(1)
    curvature_complementarity = torch.abs(kappa_a + kappa_b)
    curvature_abs_diff = torch.abs(torch.abs(kappa_a) - torch.abs(kappa_b))

    tort_a = edges_a[:, :, 4].unsqueeze(2)
    tort_b = edges_b[:, :, 4].unsqueeze(1)
    tortuosity_diff = torch.abs(tort_a - tort_b)

    nc_a = edges_a[:, :, 16].unsqueeze(2)
    nc_b = edges_b[:, :, 16].unsqueeze(1)
    notch_count_match = 1.0 / (1.0 + torch.abs(nc_a - nc_b))

    fn_a = edges_a[:, :, 17].unsqueeze(2)
    ln_a = edges_a[:, :, 18].unsqueeze(2)
    fn_b = edges_b[:, :, 17].unsqueeze(1)
    ln_b = edges_b[:, :, 18].unsqueeze(1)
    mirror_err = 0.5 * (
        torch.abs(fn_a - (1.0 - ln_b)) + torch.abs(ln_a - (1.0 - fn_b))
    )
    both_have = (nc_a > 0.5) & (nc_b > 0.5)
    neither_has = (nc_a <= 0.5) & (nc_b <= 0.5)
    aligned = torch.clamp(1.0 - mirror_err, 0.0, 1.0)
    mirrored_notch_alignment = torch.where(
        both_have, aligned, torch.where(neither_has, torch.full_like(aligned, 0.5), torch.zeros_like(aligned))
    )

    mc_a = edges_a[:, :, 7].unsqueeze(2)
    ms_a = edges_a[:, :, 8].unsqueeze(2)
    mc_b = edges_b[:, :, 7].unsqueeze(1)
    ms_b = edges_b[:, :, 8].unsqueeze(1)
    cos_sim = torch.clamp(mc_a * mc_b + ms_a * ms_b, -1.0, 1.0)

    cy_a = edges_a[:, :, 22].unsqueeze(2)
    cy_b = edges_b[:, :, 22].unsqueeze(1)
    centroid_y_diff = torch.abs(cy_a - cy_b)

    return torch.stack(
        [
            length_diff_ratio,
            curvature_complementarity,
            tortuosity_diff,
            notch_count_match,
            mirrored_notch_alignment,
            cos_sim,
            centroid_y_diff,
            curvature_abs_diff,
        ],
        dim=-1,
    )


def _cyclic_shift_neighbors(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    ONNX-safe cyclic neighbor lookup for ordered panel boundary edges `h: (N, D)`.
    Avoids `torch.roll` quirks in older ONNX opsets by using index slicing + cat.
    When `N == 1`, both previous and next neighbor equal `h` itself.
    """
    prev_h = torch.cat([h[-1:], h[:-1]], dim=0)
    next_h = torch.cat([h[1:], h[:1]], dim=0)
    return prev_h, next_h


class _CyclicGraphSAGELayer(nn.Module):
    """
    AutoSew-inspired GraphSAGE mean-aggregation layer over a panel's cyclic
    edge graph (prev edge + next edge + global panel mean + self) with residual
    connection and LayerNorm.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        # Concatenate [self, mean(prev, next), panel_mean] -> 3 * hidden_dim
        self.lin = nn.Linear(hidden_dim * 3, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        prev_h, next_h = _cyclic_shift_neighbors(h)
        neigh_mean = 0.5 * (prev_h + next_h)
        global_mean = h.mean(dim=0, keepdim=True).expand_as(h)
        agg = torch.cat([h, neigh_mean, global_mean], dim=-1)
        h = self.norm(h + self.drop(F.gelu(self.lin(agg))))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return h

    def forward_batched(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        prev_idx: torch.Tensor,
        next_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Exact batched masked equivalent of `forward` for `(B, L, D)`."""
        prev_h = h.gather(1, prev_idx.unsqueeze(-1).expand_as(h))
        next_h = h.gather(1, next_idx.unsqueeze(-1).expand_as(h))
        neigh_mean = 0.5 * (prev_h + next_h)
        m_f = mask.unsqueeze(-1).to(h.dtype)
        denom = torch.clamp(m_f.sum(dim=1, keepdim=True), min=1.0)
        global_mean = ((h * m_f).sum(dim=1, keepdim=True) / denom).expand_as(h)
        agg = torch.cat([h, neigh_mean, global_mean], dim=-1)
        h = self.norm(h + self.drop(F.gelu(self.lin(agg))))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return h * m_f


class _EdgeCrossAttentionBlock(nn.Module):
    """Lightweight bidirectional cross-attention between panel A and panel B edges."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

    def _attend(self, q_src: torch.Tensor, kv_src: torch.Tensor) -> torch.Tensor:
        nq = q_src.shape[0]
        nk = kv_src.shape[0]
        q = self.q_proj(q_src).view(nq, self.num_heads, self.head_dim).transpose(0, 1)  # (H, Nq, Hd)
        k = self.k_proj(kv_src).view(nk, self.num_heads, self.head_dim).transpose(0, 1)  # (H, Nk, Hd)
        v = self.v_proj(kv_src).view(nk, self.num_heads, self.head_dim).transpose(0, 1)  # (H, Nk, Hd)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (H, Nq, Nk)
        weights = F.softmax(attn, dim=-1)
        weights = self.drop(weights)
        ctx = torch.matmul(weights, v).transpose(0, 1).contiguous().view(nq, -1)
        return self.out_proj(ctx)

    def forward(
        self, ha: torch.Tensor, hb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ha_new = self.norm_a(ha + self.drop(self._attend(ha, hb)))
        hb_new = self.norm_b(hb + self.drop(self._attend(hb, ha)))
        return ha_new, hb_new

    def _attend_batched(
        self, q_src: torch.Tensor, kv_src: torch.Tensor, kv_mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, nq, _ = q_src.shape
        nk = kv_src.shape[1]
        q = self.q_proj(q_src).view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_src).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_src).view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Nq, Nk)
        attn = attn.masked_fill(~kv_mask[:, None, None, :], -1e9)
        weights = self.drop(F.softmax(attn, dim=-1))
        ctx = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, nq, -1)
        return self.out_proj(ctx)

    def forward_batched(
        self,
        ha: torch.Tensor,
        hb: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ha_new = self.norm_a(ha + self.drop(self._attend_batched(ha, hb, mask_b))) * mask_a.unsqueeze(-1).to(ha.dtype)
        hb_new = self.norm_b(hb + self.drop(self._attend_batched(hb, ha, mask_a))) * mask_b.unsqueeze(-1).to(hb.dtype)
        return ha_new, hb_new


def sinkhorn_log_domain_dustbin_torch(
    logits: torch.Tensor,
    dustbin_logit: torch.Tensor,
    log_temp: torch.Tensor,
    num_iters: int = 25,
) -> torch.Tensor:
    """
    Differentiable log-domain Sinkhorn-Knopp Optimal Transport with learnable
    dustbin row & column (AutoSew Eq. 5 / SuperGlue formulation).

    Args:
        logits: `(Na, Nb)` pairwise compatibility logits.
        dustbin_logit: scalar tensor for dustbin entries.
        log_temp: scalar tensor; temperature `tau = clamp(exp(log_temp), 0.15, 4.0)`.
        num_iters: Sinkhorn iterations.

    Returns:
        `log_plan`: `(Na + 1, Nb + 1)` log-probabilities where `exp(log_plan[:Na, :Nb])`
        is doubly-substochastic in `[0, 1]`.
    """
    na = logits.shape[0]
    nb = logits.shape[1]

    tau = torch.clamp(torch.exp(log_temp), min=0.15, max=4.0)
    # Build (Na+1, Nb+1) extended score matrix cleanly for ONNX export
    dust_col = dustbin_logit.view(1, 1).expand(na, 1)
    top_part = torch.cat([logits, dust_col], dim=1)  # (Na, Nb+1)
    dust_row = dustbin_logit.view(1, 1).expand(1, nb + 1)
    z = torch.cat([top_part, dust_row], dim=0) / tau  # (Na+1, Nb+1)

    # Marginal capacities: real edges = 1, dustbin row = Nb, dustbin col = Na
    zeros_a = torch.zeros(na, dtype=logits.dtype, device=logits.device)
    zeros_b = torch.zeros(nb, dtype=logits.dtype, device=logits.device)
    # Compute log(Nb) and log(Na) dynamically via tensor sum (ONNX-friendly)
    nb_float = torch.ones(nb, dtype=logits.dtype, device=logits.device).sum().unsqueeze(0)
    na_float = torch.ones(na, dtype=logits.dtype, device=logits.device).sum().unsqueeze(0)
    log_mu = torch.cat([zeros_a, torch.log(nb_float)], dim=0)  # (Na+1,)
    log_nu = torch.cat([zeros_b, torch.log(na_float)], dim=0)  # (Nb+1,)

    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)

    for _ in range(num_iters):
        u = log_mu - torch.logsumexp(z + v.unsqueeze(0), dim=1)
        v = log_nu - torch.logsumexp(z + u.unsqueeze(1), dim=0)

    log_plan = z + u.unsqueeze(1) + v.unsqueeze(0)
    return log_plan


def sinkhorn_log_domain_dustbin_batched_torch(
    logits: torch.Tensor,
    mask_a: torch.Tensor,
    mask_b: torch.Tensor,
    dustbin_logit: torch.Tensor,
    log_temp: torch.Tensor,
    num_iters: int = 25,
) -> torch.Tensor:
    """
    Exact batched masked log-domain Sinkhorn-Knopp Optimal Transport with dustbin
    slack on `(B, La, Lb)` returning `(B, La+1, Lb+1)` log-probabilities.
    """
    bsz, la, lb = logits.shape
    device = logits.device
    dtype = logits.dtype
    tau = torch.clamp(torch.exp(log_temp), min=0.15, max=4.0)

    # Extended valid masks: dustbin row (index la) and col (index lb) are always valid
    ones_col = torch.ones((bsz, 1), dtype=torch.bool, device=device)
    ext_a = torch.cat([mask_a, ones_col], dim=1)  # (B, La+1)
    ext_b = torch.cat([mask_b, ones_col], dim=1)  # (B, Lb+1)
    valid_2d = ext_a.unsqueeze(2) & ext_b.unsqueeze(1)  # (B, La+1, Lb+1)

    z = torch.full((bsz, la + 1, lb + 1), 0.0, dtype=dtype, device=device)
    z[:, :la, :lb] = logits
    z[:, :la, lb] = dustbin_logit
    z[:, la, :lb] = dustbin_logit
    z[:, la, lb] = dustbin_logit
    z = z / tau
    z = z.masked_fill(~valid_2d, -1e9)

    na_f = torch.clamp(mask_a.to(dtype).sum(dim=1), min=1.0)
    nb_f = torch.clamp(mask_b.to(dtype).sum(dim=1), min=1.0)
    log_mu = torch.zeros((bsz, la + 1), dtype=dtype, device=device)
    log_mu[:, la] = torch.log(nb_f)
    log_nu = torch.zeros((bsz, lb + 1), dtype=dtype, device=device)
    log_nu[:, lb] = torch.log(na_f)

    u = torch.zeros((bsz, la + 1), dtype=dtype, device=device)
    v = torch.zeros((bsz, lb + 1), dtype=dtype, device=device)

    for _ in range(num_iters):
        u_new = log_mu - torch.logsumexp(z + v.unsqueeze(1), dim=2)
        u = torch.where(ext_a, u_new, torch.zeros_like(u_new))
        v_new = log_nu - torch.logsumexp(z + u.unsqueeze(2), dim=1)
        v = torch.where(ext_b, v_new, torch.zeros_like(v_new))

    return z + u.unsqueeze(2) + v.unsqueeze(1)


class EdgeSeamGNN(nn.Module):
    """
    AutoSew-inspired Edge-Attention GraphSAGE GNN + Pairwise Compatibility MLP +
    Differentiable Log-Domain Sinkhorn Optimal Transport with Dustbin Slack.

    Inputs:
        `edges_a`: `(Na, 24)` raw 24-D geometric interval features
        `edges_b`: `(Nb, 24)` raw 24-D geometric interval features
    Output (`forward`):
        `seam_probs`: `(Na, Nb)` calibrated seam match probabilities in `[0, 1]`.
    """

    def __init__(
        self,
        edge_in_dim: int = 24,
        pair_in_dim: int = 8,
        hidden_dim: int = 128,
        num_gnn_layers: int = 5,
        num_heads: int = 4,
        dropout: float = 0.10,
        sinkhorn_iters: int = 25,
    ) -> None:
        super().__init__()
        self.edge_in_dim = int(edge_in_dim)
        self.pair_in_dim = int(pair_in_dim)
        self.hidden_dim = int(hidden_dim)
        self.sinkhorn_iters = int(sinkhorn_iters)

        # Normalization buffers (set from training data before training/export)
        self.register_buffer("edge_mean", torch.zeros(edge_in_dim, dtype=torch.float32))
        self.register_buffer("edge_std", torch.ones(edge_in_dim, dtype=torch.float32))
        self.register_buffer("pair_mean", torch.zeros(pair_in_dim, dtype=torch.float32))
        self.register_buffer("pair_std", torch.ones(pair_in_dim, dtype=torch.float32))

        self.input_proj = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gnn_layers = nn.ModuleList(
            [_CyclicGraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(num_gnn_layers)]
        )
        self.cross_attn = _EdgeCrossAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout)

        # Symmetric inner-product embedding head (AutoSew)
        self.embed_head = nn.Linear(hidden_dim, hidden_dim)
        self.embed_scale = 1.0 / math.sqrt(float(hidden_dim))

        # Symmetric pairwise interaction + 8-D geometric feature scorer
        # Uses [h_a + h_b, |h_a - h_b|, h_a * h_b, pair_feats_norm] -> 100% symmetric!
        pair_mlp_in = hidden_dim * 3 + pair_in_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_mlp_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Learnable Sinkhorn dustbin slack z and log-temperature
        self.dustbin_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_temp = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def set_normalization_stats(
        self,
        edge_mean: torch.Tensor,
        edge_std: torch.Tensor,
        pair_mean: torch.Tensor,
        pair_std: torch.Tensor,
    ) -> None:
        self.edge_mean.copy_(edge_mean.to(self.edge_mean.device, dtype=torch.float32))
        self.edge_std.copy_(torch.clamp(edge_std.to(self.edge_std.device, dtype=torch.float32), min=1e-4))
        self.pair_mean.copy_(pair_mean.to(self.pair_mean.device, dtype=torch.float32))
        self.pair_std.copy_(torch.clamp(pair_std.to(self.pair_std.device, dtype=torch.float32), min=1e-4))

    def encode_panel(self, edges: torch.Tensor) -> torch.Tensor:
        x = (edges - self.edge_mean) / self.edge_std
        h = self.input_proj(x)
        for layer in self.gnn_layers:
            h = layer(h)
        return h

    def compute_logits(
        self, edges_a: torch.Tensor, edges_b: torch.Tensor
    ) -> torch.Tensor:
        raw_pair = compute_pair_features_torch(edges_a, edges_b)  # (Na, Nb, 8)
        pair_norm = (raw_pair - self.pair_mean) / self.pair_std

        ha = self.encode_panel(edges_a)  # (Na, D)
        hb = self.encode_panel(edges_b)  # (Nb, D)
        ha, hb = self.cross_attn(ha, hb)

        # Symmetric inner product term
        ea = self.embed_head(ha)
        eb = self.embed_head(hb)
        dot_logits = torch.matmul(ea, eb.transpose(0, 1)) * self.embed_scale  # (Na, Nb)

        # Symmetric pairwise interaction MLP fused with 8-D geometric compatibility
        na = ha.shape[0]
        nb = hb.shape[0]
        ha_exp = ha.unsqueeze(1).expand(na, nb, self.hidden_dim)
        hb_exp = hb.unsqueeze(0).expand(na, nb, self.hidden_dim)
        sym_sum = ha_exp + hb_exp
        sym_diff = torch.abs(ha_exp - hb_exp)
        sym_prod = ha_exp * hb_exp
        fused = torch.cat([sym_sum, sym_diff, sym_prod, pair_norm], dim=-1)
        mlp_logits = self.pair_mlp(fused).squeeze(-1)  # (Na, Nb)

        return dot_logits + mlp_logits

    def forward_with_plan(
        self, edges_a: torch.Tensor, edges_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(seam_probs (Na, Nb), log_plan_full (Na+1, Nb+1), raw_logits (Na, Nb))`."""
        logits = self.compute_logits(edges_a, edges_b)
        log_plan = sinkhorn_log_domain_dustbin_torch(
            logits,
            self.dustbin_logit,
            self.log_temp,
            num_iters=self.sinkhorn_iters,
        )
        na = logits.shape[0]
        nb = logits.shape[1]
        probs = torch.clamp(torch.exp(log_plan[:na, :nb]), min=0.0, max=1.0)
        return probs, log_plan, logits

    def forward(self, edges_a: torch.Tensor, edges_b: torch.Tensor) -> torch.Tensor:
        probs, _, _ = self.forward_with_plan(edges_a, edges_b)
        return probs

    @staticmethod
    def _build_cyclic_indices(lengths: torch.Tensor, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = lengths.shape[0]
        device = lengths.device
        pos = torch.arange(max_len, device=device).unsqueeze(0).expand(bsz, max_len)
        lens = torch.clamp(lengths.unsqueeze(1), min=1)
        prev_idx = (pos - 1) % lens
        next_idx = (pos + 1) % lens
        # Clamp padded positions safely to 0
        valid = pos < lens
        prev_idx = torch.where(valid, prev_idx, torch.zeros_like(prev_idx))
        next_idx = torch.where(valid, next_idx, torch.zeros_like(next_idx))
        return prev_idx, next_idx

    def encode_panel_batched(
        self, edges: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        x = (edges - self.edge_mean) / self.edge_std
        h = self.input_proj(x) * mask.unsqueeze(-1).to(x.dtype)
        prev_idx, next_idx = self._build_cyclic_indices(lengths, edges.shape[1])
        for layer in self.gnn_layers:
            h = layer.forward_batched(h, mask, prev_idx, next_idx)
        return h

    def forward_batched_with_plan(
        self,
        edges_a: torch.Tensor,
        edges_b: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        len_a: torch.Tensor,
        len_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """High-throughput batched GPU forward matching unbatched `forward_with_plan`."""
        raw_pair = compute_pair_features_batched_torch(edges_a, edges_b)
        pair_norm = (raw_pair - self.pair_mean) / self.pair_std

        ha = self.encode_panel_batched(edges_a, mask_a, len_a)
        hb = self.encode_panel_batched(edges_b, mask_b, len_b)
        ha, hb = self.cross_attn.forward_batched(ha, hb, mask_a, mask_b)

        ea = self.embed_head(ha)
        eb = self.embed_head(hb)
        dot_logits = torch.matmul(ea, eb.transpose(1, 2)) * self.embed_scale

        bsz, la, _ = ha.shape
        lb = hb.shape[1]
        ha_exp = ha.unsqueeze(2).expand(bsz, la, lb, self.hidden_dim)
        hb_exp = hb.unsqueeze(1).expand(bsz, la, lb, self.hidden_dim)
        fused = torch.cat(
            [ha_exp + hb_exp, torch.abs(ha_exp - hb_exp), ha_exp * hb_exp, pair_norm],
            dim=-1,
        )
        mlp_logits = self.pair_mlp(fused).squeeze(-1)
        logits = dot_logits + mlp_logits

        log_plan = sinkhorn_log_domain_dustbin_batched_torch(
            logits,
            mask_a,
            mask_b,
            self.dustbin_logit,
            self.log_temp,
            num_iters=self.sinkhorn_iters,
        )
        probs = torch.clamp(torch.exp(log_plan[:, :la, :lb]), min=0.0, max=1.0)
        return probs, log_plan, logits


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class _PanelSetAttentionLayer(nn.Module):
    """
    Permutation-equivariant Multi-Head Self-Attention + FFN Transformer layer
    over the panels of a single garment (or a padded batch of garments).
    Implemented with manual Q/K/V linear projections + matmul + softmax for
    clean ONNX opset-17 export across any panel count `N >= 1`.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim * self.num_heads != self.dim:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)

        self.norm2 = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.dim * 2, self.dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Unmasked single-garment forward for `(B=1, N, D)` -> `(1, N, D)`."""
        bsz = h.shape[0]
        n_panels = h.shape[1]
        h_n = self.norm1(h)
        q = self.q_proj(h_n).view(bsz, n_panels, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_n).view(bsz, n_panels, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_n).view(bsz, n_panels, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        weights = self.drop(F.softmax(attn, dim=-1))
        ctx = (
            torch.matmul(weights, v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, n_panels, self.dim)
        )
        h = h + self.drop(self.out_proj(ctx))
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h

    def forward_batched(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Batched masked forward for `(B, max_N, D)` with bool `mask: (B, max_N)`."""
        bsz, n_panels, _ = h.shape
        m_f = mask.unsqueeze(-1).to(h.dtype)
        h_n = self.norm1(h)
        q = self.q_proj(h_n).view(bsz, n_panels, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_n).view(bsz, n_panels, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_n).view(bsz, n_panels, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn = attn.masked_fill(~mask[:, None, None, :], -1e9)
        weights = self.drop(F.softmax(attn, dim=-1))
        ctx = (
            torch.matmul(weights, v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, n_panels, self.dim)
        )
        h = (h + self.drop(self.out_proj(ctx))) * m_f
        h = (h + self.drop(self.ffn(self.norm2(h)))) * m_f
        return h


class PanelRoleNet(nn.Module):
    """
    Permutation-equivariant Set-Transformer / Cross-Panel Context Network over
    48-D geometric panel descriptors (`(N, 48) -> (N, 15)`).

    Treats all panels of a garment as an unordered set (no positional encoding),
    runs a per-panel residual MLP stem followed by Multi-Head Self-Attention
    cross-panel interaction layers and global garment-context pooling fusion.
    """

    def __init__(
        self,
        in_dim: int = 48,
        num_classes: int = 15,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        num_heads: int = 4,
        num_attn_layers: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.num_attn_layers = int(num_attn_layers)
        self.dropout = float(dropout)

        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))

        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.attn_layers = nn.ModuleList(
            [
                _PanelSetAttentionLayer(
                    hidden_dim, num_heads=num_heads, dropout=dropout
                )
                for _ in range(num_attn_layers)
            ]
        )
        self.post_attn_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    @torch.no_grad()
    def set_normalization_stats(
        self, mean: torch.Tensor, std: torch.Tensor
    ) -> None:
        self.feat_mean.copy_(mean.to(self.feat_mean.device, dtype=torch.float32))
        self.feat_std.copy_(torch.clamp(std.to(self.feat_std.device, dtype=torch.float32), min=1e-4))

    def forward_logits(self, panel_features: torch.Tensor) -> torch.Tensor:
        x = (panel_features - self.feat_mean) / self.feat_std
        h = self.stem(x.unsqueeze(0))  # (1, N, D)
        for blk in self.blocks:
            h = blk(h)
        for layer in self.attn_layers:
            h = layer(h)
        h = self.post_attn_norm(h)
        garment_ctx = h.mean(dim=1, keepdim=True).expand_as(h)
        logits = self.head(torch.cat([h, garment_ctx], dim=-1))  # (1, N, num_classes)
        return logits.squeeze(0)

    def forward_logits_batched(
        self, panel_features: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Batched garment-set forward for `(B, max_N, 48)` with bool `mask: (B, max_N)`.
        Returns `(B, max_N, num_classes)`.
        """
        m_f = mask.unsqueeze(-1).to(panel_features.dtype)
        x = ((panel_features - self.feat_mean) / self.feat_std) * m_f
        h = self.stem(x) * m_f
        for blk in self.blocks:
            h = blk(h) * m_f
        for layer in self.attn_layers:
            h = layer.forward_batched(h, mask)
        h = self.post_attn_norm(h) * m_f
        denom = torch.clamp(m_f.sum(dim=1, keepdim=True), min=1.0)
        garment_ctx = ((h * m_f).sum(dim=1, keepdim=True) / denom).expand_as(h)
        logits = self.head(torch.cat([h, garment_ctx], dim=-1))
        return logits * m_f

    def forward(self, panel_features: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(panel_features), dim=-1)


__all__ = [
    "EdgeSeamGNN",
    "PanelRoleNet",
    "compute_pair_features_torch",
    "sinkhorn_log_domain_dustbin_torch",
]
