# SPDX-License-Identifier: Apache-2.0
"""Gaudi2 native speculative decoding execution layer (zero CUDA / Triton / sgl_kernel).

Supports NGRAM (linear chain), EAGLE / EAGLE3 / NEXTN (MTP), and STANDALONE
speculative decoding inside single-graph `torch.gaudi.graph` decode/verify/draft.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Pure-Gaudi Device Helpers (Zero Triton, Zero Host Sync on Hot Path) ───────


def _is_gaudi_tensor(t: Optional[torch.Tensor]) -> bool:
    return isinstance(t, torch.Tensor) and t.device.type == "gaudi"


def gaudi_assign_req_to_token_pool(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    batch_size: int,
) -> None:
    """Write `out_cache_loc` slices into `req_to_token[req_idx, start:end]` (zero Triton)."""
    if batch_size <= 0 or out_cache_loc.numel() == 0:
        return
    req_cpu = req_pool_indices[:batch_size].to("cpu").tolist()
    starts_cpu = start_offset[:batch_size].to("cpu").tolist()
    ends_cpu = end_offset[:batch_size].to("cpu").tolist()

    loc_i32 = (
        out_cache_loc
        if out_cache_loc.dtype == req_to_token.dtype
        else out_cache_loc.to(req_to_token.dtype)
    )
    off = 0
    for i in range(batch_size):
        s = int(starts_cpu[i])
        e = int(ends_cpu[i])
        cnt = e - s
        if cnt > 0:
            req_to_token[int(req_cpu[i]), s:e].copy_(loc_i32[off : off + cnt])
            off += cnt


_ARANGE_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _cached_arange(n: int, dtype: torch.dtype, device) -> torch.Tensor:
    key = (str(device), int(n), dtype)
    t = _ARANGE_CACHE.get(key)
    if t is None:
        t = torch.arange(int(n), dtype=dtype, device=device)
        _ARANGE_CACHE[key] = t
    return t


def gaudi_assign_extend_cache_locs(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
    device,
) -> torch.Tensor:
    """Vectorized zero-sync gather of `[batch_size * draft_token_num]` KV cache slots."""
    if batch_size <= 0 or draft_token_num <= 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    pool_len = int(req_to_token.shape[1])
    offs = _cached_arange(draft_token_num, torch.int64, device)
    rows = req_pool_indices[:batch_size].to(torch.int64).unsqueeze(1)
    cols = start_offset[:batch_size].to(torch.int64).unsqueeze(1) + offs.unsqueeze(0)
    flat_idx = (rows * pool_len + cols).reshape(-1)
    return req_to_token.reshape(-1).index_select(0, flat_idx).to(torch.int64).contiguous()


def gaudi_assign_draft_cache_locs_contiguous(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    pool_len: int,
    topk: int,
    speculative_num_steps: int,
) -> None:
    """Vectorized zero-sync gather of `[bs * topk * num_steps]` draft write slots."""
    bs = int(req_pool_indices.shape[0])
    copy_len = int(topk) * int(speculative_num_steps)
    if bs <= 0 or copy_len <= 0:
        return
    dev = req_to_token.device
    offs = torch.arange(copy_len, dtype=torch.int64, device=dev)
    rows = req_pool_indices.to(torch.int64).unsqueeze(1)
    cols = seq_lens.to(torch.int64).unsqueeze(1) + offs.unsqueeze(0)
    flat_idx = (rows * int(pool_len) + cols).reshape(-1)
    gathered = req_to_token.reshape(-1).index_select(0, flat_idx).to(out_cache_loc.dtype)
    out_cache_loc.copy_(gathered)


def gaudi_fill_bonus_tokens(
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    accept_stride: int,
    batch_size: int,
) -> None:
    """Extract each request's last accepted (bonus) token without host sync."""
    if batch_size <= 0:
        return
    dev = accept_tokens.device
    base = torch.arange(batch_size, dtype=torch.int64, device=dev) * int(accept_stride)
    idx = base + (accept_lens[:batch_size].to(torch.int64) - 1).clamp(min=0)
    vals = accept_tokens.reshape(-1).index_select(0, idx).to(bonus_tokens.dtype)
    bonus_tokens[:batch_size].copy_(vals)


def gaudi_fill_accept_out_cache_loc(
    accept_index: torch.Tensor,
    out_cache_loc: torch.Tensor,
    accept_out_cache_loc: torch.Tensor,
    size: int,
) -> None:
    """Compact accepted `out_cache_loc[accept_index[i]]` (skipping -1 sentinels)."""
    flat = accept_index.reshape(-1)[:size]
    valid = flat > -1
    valid_idx = flat[valid].to(torch.int64)
    n_valid = int(valid_idx.shape[0])
    if n_valid > 0:
        gathered = out_cache_loc.index_select(0, valid_idx).to(
            accept_out_cache_loc.dtype
        )
        accept_out_cache_loc[:n_valid].copy_(gathered)


def gaudi_gather_spec_extras(
    indices: torch.Tensor,
    topk_p_buf: torch.Tensor,
    topk_index_buf: torch.Tensor,
    output_tokens_buf: torch.Tensor,
    hidden_states_buf: Optional[torch.Tensor],
):
    """Pure-Gaudi row gather for Overlap Scheduler FutureMap spec extras."""
    idx = indices.to(torch.int64).contiguous()
    topk_p = topk_p_buf.index_select(0, idx)
    topk_index = topk_index_buf.index_select(0, idx)
    bonus_tokens = output_tokens_buf.index_select(0, idx)
    hidden_states = (
        hidden_states_buf.index_select(0, idx)
        if hidden_states_buf is not None
        else None
    )
    return topk_p, topk_index, bonus_tokens, hidden_states


# ── Tree / Chain Construction & Greedy / Stochastic Verification ──────────────


def gaudi_reconstruct_indices_from_tree_mask(
    tree_mask: torch.Tensor,
    verified_seq_len: torch.Tensor,
    positions: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
) -> None:
    """Compute positions and retrieval links from a flattened `[bs, K, K]` bool tree mask."""
    bs = int(batch_size)
    k = int(draft_token_num)
    if bs <= 0 or k <= 0:
        return
    dev = positions.device
    mask_3d = tree_mask.view(bs, k, k)
    # Depth of node i is (number of ancestors in [0..i]) - 1 = row_sum - 1.
    depths = mask_3d.to(torch.int64).sum(dim=-1) - 1  # [bs, k]
    pos_2d = verified_seq_len[:bs].to(torch.int64).unsqueeze(1) + depths
    positions[: bs * k].copy_(pos_2d.reshape(-1).to(positions.dtype))

    idx_2d = torch.arange(bs * k, dtype=retrive_index.dtype, device=dev).view(bs, k)
    retrive_index[:bs, :k].copy_(idx_2d)

    # Fast exact vectorized path when every row is a lower-triangular linear chain.
    r = torch.arange(k, dtype=torch.int64, device=dev)
    tril = r.unsqueeze(1) >= r.unsqueeze(0)
    if bool((mask_3d == tril.unsqueeze(0)).all().item()):
        nxt = torch.arange(1, k + 1, dtype=retrive_next_token.dtype, device=dev)
        nxt[-1] = -1
        retrive_next_token[:bs, :k].copy_(nxt.unsqueeze(0).expand(bs, k))
        retrive_next_sibling[:bs, :k].fill_(-1)
        return

    # General tree fallback (host derivation, small K <= 64).
    mask_np = mask_3d.to("cpu").numpy().astype(bool)
    node_order = np.arange(k)
    ancestors = mask_np & (node_order < node_order[:, None])
    parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)
    next_tok = np.full((bs, k), -1, dtype=np.int64)
    next_sib = np.full((bs, k), -1, dtype=np.int64)
    for b in range(bs):
        earliest_child = {}
        for i in range(k - 1, -1, -1):
            next_tok[b, i] = earliest_child.get(i, -1)
            p = int(parents[b, i])
            if p >= 0:
                next_sib[b, i] = earliest_child.get(p, -1)
                earliest_child[p] = i
    retrive_next_token[:bs, :k].copy_(
        torch.from_numpy(next_tok).to(device=dev, dtype=retrive_next_token.dtype)
    )
    retrive_next_sibling[:bs, :k].copy_(
        torch.from_numpy(next_sib).to(device=dev, dtype=retrive_next_sibling.dtype)
    )


def gaudi_build_tree_kernel_efficient(
    bonus_tokens: torch.Tensor,
    parent_list: torch.Tensor,
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode=None,
    tree_mask_buf: Optional[torch.Tensor] = None,
    position_buf: Optional[torch.Tensor] = None,
):
    """Build EAGLE/NEXTN/STANDALONE verify tree metadata on Gaudi (zero Triton/sgl_kernel)."""
    bs = int(seq_lens.numel())
    k = int(num_verify_tokens)
    dev = seq_lens.device

    draft_tokens_out = torch.cat(
        (bonus_tokens.unsqueeze(1), draft_tokens), dim=1
    ).flatten()

    if position_buf is not None:
        positions = position_buf
    else:
        positions = torch.empty((bs * k,), device=dev, dtype=torch.int64)

    # Fast zero-sync vectorized path for linear chain (topk == 1, k == spec_steps + 1).
    if int(topk) == 1 and k == int(spec_steps) + 1:
        offs = torch.arange(k, dtype=torch.int64, device=dev)
        positions[: bs * k].copy_(
            (seq_lens.to(torch.int64).unsqueeze(1) + offs.unsqueeze(0)).reshape(-1)
        )
        retrieve_index = torch.arange(bs * k, dtype=torch.int64, device=dev).view(bs, k)
        nxt = torch.arange(1, k + 1, dtype=torch.int64, device=dev)
        nxt[-1] = -1
        retrieve_next_token = nxt.unsqueeze(0).expand(bs, k).contiguous()
        retrieve_next_sibling = torch.full((bs, k), -1, dtype=torch.int64, device=dev)
        # GaudiAttnBackend uses hardware causal masking for topk=1 chains;
        # return a tiny placeholder mask on device (or reuse tree_mask_buf if provided).
        tree_mask = (
            tree_mask_buf
            if tree_mask_buf is not None
            else torch.ones((bs * k * k,), dtype=torch.bool, device=dev)
        )
        return (
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens_out,
        )

    # General topk > 1 tree construction (exact match to sgl_build_tree_kernel_efficient_triton).
    sel_cpu = top_scores_index.to("cpu").tolist()
    par_cpu = parent_list.to("cpu").tolist() if parent_list.numel() > 0 else [[] for _ in range(bs)]
    seq_cpu = seq_lens.to("cpu").tolist()

    ret_idx_np = np.arange(bs * k, dtype=np.int64).reshape(bs, k)
    ret_next_np = np.full((bs, k), -1, dtype=np.int64)
    ret_sib_np = np.full((bs, k), -1, dtype=np.int64)
    pos_np = np.zeros((bs, k), dtype=np.int64)
    mask_np = np.zeros((bs, k, k), dtype=bool)

    for b in range(bs):
        sl = int(seq_cpu[b])
        pos_np[b, 0] = sl
        mask_np[b, 0, 0] = True
        sel_b = sel_cpu[b]
        par_b = par_cpu[b]
        sel_to_pos = {int(sel_b[pp]): pp + 1 for pp in range(k - 1)}

        parent_of = [-1] * k
        for i in range(k - 1, 0, -1):
            parent_tb_idx = int(sel_b[i - 1]) // int(topk)
            if parent_tb_idx == 0:
                p_pos = 0
            else:
                p_tok_idx = int(par_b[parent_tb_idx])
                p_pos = sel_to_pos.get(p_tok_idx, 0)
            parent_of[i] = p_pos
            prev_child = ret_next_np[b, p_pos]
            ret_next_np[b, p_pos] = i
            if prev_child != -1:
                ret_sib_np[b, i] = prev_child

        for i in range(1, k):
            cur = i
            depth = 0
            mask_np[b, i, 0] = True
            while cur > 0 and depth < spec_steps:
                mask_np[b, i, cur] = True
                cur = parent_of[cur]
                depth += 1
            pos_np[b, i] = sl + depth

    positions[: bs * k].copy_(torch.from_numpy(pos_np.reshape(-1)).to(dev))
    retrieve_index = torch.from_numpy(ret_idx_np).to(dev)
    retrieve_next_token = torch.from_numpy(ret_next_np).to(dev)
    retrieve_next_sibling = torch.from_numpy(ret_sib_np).to(dev)
    tree_mask = (
        tree_mask_buf
        if tree_mask_buf is not None
        else torch.from_numpy(mask_np.reshape(-1)).to(dev)
    )
    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens_out,
    )


def gaudi_verify_tree_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    target_predict: torch.Tensor,
    topk: int = -1,
):
    """Exact greedy tree/chain verification on Gaudi (zero-sync vectorized for chains)."""
    bs, k = candidates.shape
    max_accept = int(accept_index.shape[1])
    dev = candidates.device
    if bs == 0 or k == 0:
        return predicts, accept_index, accept_token_num

    # Detect linear chain: explicit topk == 1, pre-tagged chain link tensor, or single-path links.
    is_chain = int(topk) == 1 or bool(
        getattr(retrieve_next_token, "_gaudi_is_linear_chain", False)
    )
    if not is_chain:
        nxt_chain = torch.arange(1, k + 1, dtype=retrieve_next_token.dtype, device=dev)
        nxt_chain[-1] = -1
        is_chain = bool(
            (retrieve_next_token == nxt_chain.unsqueeze(0)).all().item()
            and (retrieve_next_sibling == -1).all().item()
        )

    if is_chain:
        # Vectorized zero-sync linear-chain greedy verify:
        # draft token candidates[:, 1:] compared against target_predict[:, :-1].
        if k > 1 and max_accept > 1:
            cmp_len = min(k - 1, max_accept - 1)
            c_cmp = candidates[:, 1 : 1 + cmp_len]
            t_cmp = target_predict[:, :cmp_len]
            if c_cmp.dtype != t_cmp.dtype:
                c_cmp = c_cmp.to(torch.int64)
                t_cmp = t_cmp.to(torch.int64)
            matches = c_cmp == t_cmp
            mismatch_prefix = torch.cumsum(
                (~matches).to(torch.int32), dim=1, dtype=torch.int32
            )
            num_draft_ok = (mismatch_prefix == 0).to(torch.int32).sum(dim=1)
        else:
            num_draft_ok = torch.zeros((bs,), dtype=torch.int32, device=dev)

        accept_token_num[:bs].copy_(num_draft_ok.to(accept_token_num.dtype))

        cols = _cached_arange(max_accept, torch.int32, dev).unsqueeze(0)
        valid_mask = cols <= num_draft_ok.unsqueeze(1)
        base_idx = _cached_arange(bs, torch.int32, dev).unsqueeze(1) * k + cols
        neg_one = torch.full_like(base_idx, -1)
        accept_index[:bs, :max_accept].copy_(
            torch.where(valid_mask, base_idx, neg_one).to(accept_index.dtype)
        )
        # Every accepted position j in [0..num_draft_ok] predicts target_predict[b, j].
        predicts[: bs * k].copy_(target_predict.reshape(-1).to(predicts.dtype))
        return predicts, accept_index, accept_token_num

    # General tree greedy traversal (matches verify_tree_greedy_kernel_triton exactly).
    cand_cpu = candidates.to("cpu").tolist()
    tgt_cpu = target_predict.to("cpu").tolist()
    ridx_cpu = retrieve_index.to("cpu").tolist()
    rnxt_cpu = retrieve_next_token.to("cpu").tolist()
    rsib_cpu = retrieve_next_sibling.to("cpu").tolist()

    pred_np = np.zeros((bs * k,), dtype=np.int32)
    acc_idx_np = np.full((bs, max_accept), -1, dtype=np.int32)
    acc_num_np = np.zeros((bs,), dtype=np.int32)

    for b in range(bs):
        last_accept = int(ridx_cpu[b][0])
        acc_idx_np[b, 0] = last_accept
        num_acc = 0
        cur = 0
        for _ in range(1, max_accept):
            cur = int(rnxt_cpu[b][cur])
            t_row = last_accept // k
            t_col = last_accept % k
            t_tok = int(tgt_cpu[t_row][t_col])
            matched = False
            while cur != -1:
                if int(cand_cpu[b][cur]) == t_tok:
                    pred_np[last_accept] = t_tok
                    num_acc += 1
                    last_accept = int(ridx_cpu[b][cur])
                    acc_idx_np[b, num_acc] = last_accept
                    matched = True
                    break
                cur = int(rsib_cpu[b][cur])
            if not matched:
                break
        acc_num_np[b] = num_acc
        t_row = last_accept // k
        t_col = last_accept % k
        pred_np[last_accept] = int(tgt_cpu[t_row][t_col])

    predicts[: bs * k].copy_(torch.from_numpy(pred_np).to(device=dev, dtype=predicts.dtype))
    accept_index[:bs, :max_accept].copy_(
        torch.from_numpy(acc_idx_np).to(device=dev, dtype=accept_index.dtype)
    )
    accept_token_num[:bs].copy_(
        torch.from_numpy(acc_num_np).to(device=dev, dtype=accept_token_num.dtype)
    )
    return predicts, accept_index, accept_token_num


def gaudi_top_k_renorm_prob(probs: torch.Tensor, top_k: torch.Tensor) -> torch.Tensor:
    """Exact top-k probability renormalization (avoids large-vocab TPC sort stalls)."""
    orig_dtype = probs.dtype
    orig_device = probs.device
    run_on_cpu = orig_device.type == "gaudi" and int(probs.shape[-1]) > 2048
    p = probs.to("cpu", dtype=torch.float32) if run_on_cpu else probs.float()
    if top_k.ndim == 0:
        k_val = int(top_k.item())
        if k_val <= 0 or k_val >= p.shape[-1]:
            return probs
        vals, idx = torch.topk(p, k_val, dim=-1)
        out = torch.zeros_like(p)
        out.scatter_(-1, idx, vals)
        denom = out.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return (out / denom).to(device=orig_device, dtype=orig_dtype)
    k_cpu = top_k.to("cpu").tolist()
    max_k = max((int(x) for x in k_cpu if int(x) > 0), default=0)
    if max_k <= 0:
        return probs
    vocab = int(p.shape[-1])
    out = p.clone()
    for i, kv in enumerate(k_cpu):
        ki = int(kv)
        if 0 < ki < vocab:
            vals, idx = torch.topk(p[i], ki, dim=-1)
            row = torch.zeros_like(p[i])
            row.scatter_(0, idx, vals)
            out[i] = row / row.sum().clamp(min=1e-12)
    return out.to(device=orig_device, dtype=orig_dtype)


def gaudi_top_p_renorm_prob(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Exact nucleus (top-p) probability renormalization (host-accelerated for large vocabs)."""
    orig_dtype = probs.dtype
    orig_device = probs.device
    run_on_cpu = orig_device.type == "gaudi" and int(probs.shape[-1]) > 2048
    p = probs.to("cpu", dtype=torch.float32) if run_on_cpu else probs.float()
    sorted_p, sorted_idx = torch.sort(p, dim=-1, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    tp = top_p.to(p.device, dtype=torch.float32)
    if tp.ndim == 1:
        tp = tp.unsqueeze(-1)
    # Keep first token plus all tokens where prefix cumulative prob before token < top_p.
    keep = (cum - sorted_p) < tp
    keep[..., 0] = True
    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    denom = filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    renorm_sorted = filtered / denom
    out = torch.zeros_like(p)
    out.scatter_(-1, sorted_idx, renorm_sorted)
    return out.to(device=orig_device, dtype=orig_dtype)


def _sample_from_probs_1d(probs_1d: torch.Tensor, u: float) -> int:
    """Deterministic inverse-CDF sample from a 1D FP32 probability vector."""
    cum = torch.cumsum(probs_1d.float(), dim=0)
    total = float(cum[-1].item())
    if total <= 0.0:
        return int(torch.argmax(probs_1d).item())
    thresh = min(max(u, 0.0), 1.0 - 1e-7) * total
    idx = int(torch.searchsorted(cum, torch.tensor(thresh, device=cum.device)).item())
    return min(idx, int(probs_1d.shape[0]) - 1)


def gaudi_speculative_sampling(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
    use_rejection_sampling: bool = False,
):
    """Exact stochastic speculative verify (both target-only & Leviathan rejection sampling)."""
    bs, k = candidates.shape
    max_accept = int(accept_index.shape[1])
    dev = candidates.device
    if bs == 0 or k == 0:
        return

    cand_cpu = candidates.to("cpu").tolist()
    ridx_cpu = retrive_index.to("cpu").tolist()
    rnxt_cpu = retrive_next_token.to("cpu").tolist()
    rsib_cpu = retrive_next_sibling.to("cpu").tolist()
    coins_cpu = uniform_samples.to("cpu").tolist()
    final_coins_cpu = uniform_samples_for_final_sampling.to("cpu").tolist()
    tp_cpu = target_probs.float().to("cpu")
    dp_cpu = draft_probs.float().to("cpu") if use_rejection_sampling else None

    pred_np = np.zeros((bs * k,), dtype=np.int32)
    acc_idx_np = np.full((bs, max_accept), -1, dtype=np.int32)
    acc_num_np = np.zeros((bs,), dtype=np.int32)

    for b in range(bs):
        last_accept = int(ridx_cpu[b][0])
        acc_idx_np[b, 0] = last_accept
        num_acc = 0
        cur = 0
        rejected_p = None
        for depth in range(1, max_accept):
            cur = int(rnxt_cpu[b][cur])
            t_col = last_accept % k
            p_dist = tp_cpu[b, t_col]
            matched = False
            while cur != -1:
                tok = int(cand_cpu[b][cur])
                coin = float(coins_cpu[b][cur])
                p_tok = float(p_dist[tok].item())
                if use_rejection_sampling and dp_cpu is not None:
                    q_dist = dp_cpu[b, depth - 1]
                    q_tok = float(q_dist[tok].item())
                    accepted = coin * q_tok < p_tok
                else:
                    accepted = coin < p_tok * float(threshold_single)
                if accepted:
                    pred_np[last_accept] = tok
                    num_acc += 1
                    last_accept = int(ridx_cpu[b][cur])
                    acc_idx_np[b, num_acc] = last_accept
                    matched = True
                    break
                if use_rejection_sampling and dp_cpu is not None:
                    q_dist = dp_cpu[b, depth - 1]
                    rejected_p = torch.clamp(p_dist - q_dist, min=0.0)
                else:
                    p_dist = p_dist.clone()
                    p_dist[tok] = 0.0
                    rejected_p = p_dist
                cur = int(rsib_cpu[b][cur])
            if not matched:
                break

        acc_num_np[b] = num_acc
        final_col = last_accept % k
        dist = rejected_p if rejected_p is not None else tp_cpu[b, final_col]
        if float(dist.sum().item()) <= 1e-12:
            dist = tp_cpu[b, final_col]
        pred_np[last_accept] = _sample_from_probs_1d(dist, float(final_coins_cpu[b]))

    predicts[: bs * k].copy_(torch.from_numpy(pred_np).to(device=dev, dtype=predicts.dtype))
    accept_index[:bs, :max_accept].copy_(
        torch.from_numpy(acc_idx_np).to(device=dev, dtype=accept_index.dtype)
    )
    accept_token_num[:bs].copy_(
        torch.from_numpy(acc_num_np).to(device=dev, dtype=accept_token_num.dtype)
    )


def gaudi_move_accept_tokens_to_target_kvcache(
    batch,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    token_to_kv_pool_allocator,
) -> None:
    """Relocate accepted KV cache slots on Gaudi (0-copy no-op for contiguous linear chains)."""
    bs = int(len(batch.seq_lens))
    if bs == 0 or accept_index.numel() == 0:
        return
    width = int(accept_index.shape[1])
    k = int(batch.out_cache_loc.shape[0]) // bs if bs > 0 else width

    # Fast O(1) zero-sync check: for linear chains (NGRAM max_bfs_breadth=1, EAGLE/MTP topk=1),
    # every accepted token j in [0..num_correct_drafts[b]] sits at accept_index[b, j] == b*k + j,
    # whose out_cache_loc IS ALREADY req_to_token[req[b], seq_len[b] + j] -> 0-copy identity!
    spec_info = getattr(batch, "spec_info", None)
    if (
        getattr(spec_info, "tree_topk", -1) == 1
        or bool(getattr(spec_info, "_gaudi_is_linear_chain", False))
    ):
        return

    dev = accept_index.device
    cols = _cached_arange(width, accept_index.dtype, dev).unsqueeze(0)
    expected = _cached_arange(bs, accept_index.dtype, dev).unsqueeze(1) * k + cols
    valid = accept_index != -1
    if bool(((accept_index == expected) | (~valid)).all().item()):
        return

    # General tree compaction path (topk > 1).
    req_cpu = batch.req_pool_indices[:bs].to("cpu").tolist()
    seq_cpu = batch.seq_lens[:bs].to("cpu").tolist()
    nc_cpu = num_correct_drafts[:bs].to("cpu").tolist()
    req_to_token = batch.req_to_token_pool.req_to_token
    pool_len = int(req_to_token.shape[1])

    tgt_flat_idx = []
    for i in range(bs):
        row = int(req_cpu[i])
        s = int(seq_cpu[i])
        cnt = int(nc_cpu[i]) + 1
        for c in range(cnt):
            tgt_flat_idx.append(row * pool_len + s + c)

    if not tgt_flat_idx:
        return
    tgt_idx_t = torch.tensor(tgt_flat_idx, dtype=torch.int64, device=dev)
    tgt_cache_loc = req_to_token.reshape(-1).index_select(0, tgt_idx_t).to(torch.int64)
    src_valid = accept_index.reshape(-1)[valid.reshape(-1)].to(torch.int64)
    src_cache_loc = batch.out_cache_loc.index_select(0, src_valid).to(torch.int64)
    token_to_kv_pool_allocator.get_kvcache().move_kv_cache(tgt_cache_loc, src_cache_loc)


# ── Native Gaudi `eagle_sample` & `GaudiNGRAMWorker` (Zero `sgl_kernel` Imports) ─


def _derive_tree_links(
    mask: np.ndarray, bs: int, draft_token_num: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-side `(retrieve_next_token, retrieve_next_sibling)` for grammar mask derivation."""
    tree = mask.reshape(bs, draft_token_num, draft_token_num)
    node_order = np.arange(draft_token_num)
    ancestors = tree & (node_order < node_order[:, None])
    parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)

    next_token = np.full((bs, draft_token_num), -1, dtype=np.int64)
    next_sibling = np.full((bs, draft_token_num), -1, dtype=np.int64)
    for b in range(bs):
        earliest_child_of: dict[int, int] = {}
        for i in reversed(range(draft_token_num)):
            next_token[b, i] = earliest_child_of.get(i, -1)
            parent = int(parents[b, i])
            if parent >= 0:
                next_sibling[b, i] = earliest_child_of.get(parent, -1)
                earliest_child_of[parent] = i
    return torch.from_numpy(next_token), torch.from_numpy(next_sibling)


def gaudi_eagle_sample(
    verify_input,
    batch,
    logits_output,
    vocab_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gaudi2 native speculative verify sampler (zero `sgl_kernel` / Triton imports)."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel, get_server_args, get_spec
    from sglang.srt.sampling.penaltylib.repetition_penalty import (
        apply_scaling_penalties,
    )
    from sglang.srt.speculative.eagle_utils import _verify_coins
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_TOKEN_MODE,
        generate_simulated_accept_index,
    )
    from sglang.srt.utils.async_probe import maybe_detect_nan, sanitize_nan_logits

    device = batch.device
    if batch.forward_mode.is_idle():
        predict = torch.empty(0, dtype=torch.int32, device=device)
        num_correct_drafts = torch.empty(0, dtype=torch.int32, device=device)
        accept_index = torch.empty(0, dtype=torch.int32, device=device)
        return predict, num_correct_drafts, accept_index

    bs = len(batch.seq_lens)
    sampling_info = batch.sampling_info
    next_token_logits = logits_output.next_token_logits

    sanitize_nan_logits(next_token_logits, "verify: target model logits")

    if sampling_info.acc_additive_penalties is not None:
        next_token_logits.add_(
            torch.repeat_interleave(
                sampling_info.acc_additive_penalties,
                verify_input.draft_token_num,
                dim=0,
            )
        )
    if sampling_info.acc_scaling_penalties is not None:
        apply_scaling_penalties(
            next_token_logits,
            torch.repeat_interleave(
                sampling_info.acc_scaling_penalties,
                verify_input.draft_token_num,
                dim=0,
            ),
        )
    if sampling_info.logit_bias is not None:
        next_token_logits.add_(
            torch.repeat_interleave(
                sampling_info.logit_bias, verify_input.draft_token_num, dim=0
            )
        )

    if vocab_mask is not None:
        assert verify_input.grammar is not None
        verify_input.grammar.apply_vocab_mask(
            logits=next_token_logits, vocab_mask=vocab_mask
        )

    candidates = verify_input.draft_token.reshape(bs, verify_input.draft_token_num)
    predict_shape = list(next_token_logits.shape)[:-1]
    predict = torch.zeros(predict_shape, dtype=torch.int32, device=device).flatten()
    accept_index = torch.full(
        (bs, verify_input.max_tree_depth), -1, dtype=torch.int32, device=device
    )
    num_correct_drafts = torch.empty((bs,), dtype=torch.int32, device=device)

    target_predict = None
    if sampling_info.is_all_greedy:
        target_predict = torch.argmax(next_token_logits, dim=-1).reshape(
            bs, verify_input.draft_token_num
        )
        predict, accept_index, num_correct_drafts = gaudi_verify_tree_greedy(
            predicts=predict,
            accept_index=accept_index,
            accept_token_num=num_correct_drafts,
            candidates=candidates,
            retrieve_index=verify_input.retrieve_index,
            retrieve_next_token=verify_input.retrieve_next_token,
            retrieve_next_sibling=verify_input.retrieve_next_sibling,
            target_predict=target_predict,
            topk=verify_input.tree_topk,
        )
    else:
        use_rejection_sampling = get_server_args().speculative_use_rejection_sampling

        expanded_temperature = torch.repeat_interleave(
            sampling_info.temperatures, verify_input.draft_token_num, dim=0
        )
        target_probs = F.softmax(next_token_logits / expanded_temperature, dim=-1)
        maybe_detect_nan(target_probs, "v2 verify: target_probs after softmax")
        if sampling_info.need_top_k_sampling:
            target_probs = gaudi_top_k_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.top_ks, verify_input.draft_token_num, dim=0
                ),
            )
            maybe_detect_nan(target_probs, "v2 verify: target_probs after top_k_renorm")
        if sampling_info.need_top_p_sampling:
            target_probs = gaudi_top_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.top_ps, verify_input.draft_token_num, dim=0
                ),
            )
            maybe_detect_nan(target_probs, "v2 verify: target_probs after top_p_renorm")

        target_probs = target_probs.reshape(bs, verify_input.draft_token_num, -1)
        draft_probs = (
            verify_input.draft_probs
            if use_rejection_sampling
            else torch.zeros_like(target_probs)
        )
        if use_rejection_sampling and (
            draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
        ):
            raise ValueError(
                "Rejection sampling requires a target-vocab draft proposal "
                "distribution; the current speculative algorithm/draft worker "
                "does not produce one (draft_probs missing or vocab-mismatched)."
            )

        coins, coins_for_final_sampling = _verify_coins(
            sampling_info=sampling_info,
            seq_lens=batch.seq_lens,
            draft_token_num=verify_input.draft_token_num,
            candidates=candidates,
            device=device,
        )
        gaudi_speculative_sampling(
            predicts=predict,
            accept_index=accept_index,
            accept_token_num=num_correct_drafts,
            candidates=candidates,
            retrive_index=verify_input.retrieve_index,
            retrive_next_token=verify_input.retrieve_next_token,
            retrive_next_sibling=verify_input.retrieve_next_sibling,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=get_spec().speculative_accept_threshold_single,
            threshold_acc=get_spec().speculative_accept_threshold_acc,
            deterministic=True,
            use_rejection_sampling=use_rejection_sampling,
        )

        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_tp_group()
        )
        if tp_group.world_size > 1:
            tp_group.broadcast(predict, src=0)
            tp_group.broadcast(accept_index, src=0)
            tp_group.broadcast(num_correct_drafts, src=0)

    if SIMULATE_ACC_LEN > 0:
        if SIMULATE_ACC_TOKEN_MODE not in ("fixed", "real-draft-token"):
            raise ValueError(
                "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
                f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or 'real-draft-token'."
            )
        if SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
            if verify_input.tree_topk != 1:
                raise ValueError(
                    "SGLANG_SIMULATE_ACC_LEN with real draft tokens currently "
                    "requires speculative_eagle_topk=1."
                )
            if target_predict is None:
                target_predict = torch.argmax(next_token_logits, dim=-1).reshape(
                    bs, verify_input.draft_token_num
                )
        accept_index = generate_simulated_accept_index(
            accept_index=accept_index,
            predict=predict,
            num_correct_drafts=num_correct_drafts,
            candidates=candidates,
            target_predict=target_predict,
            simulate_acc_len=SIMULATE_ACC_LEN,
            simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
            bs=bs,
            spec_steps=verify_input.max_tree_depth - 1,
        )

    return predict, num_correct_drafts + 1, accept_index


_GAUDI_NGRAM_WORKER_CLS = None


def _get_gaudi_ngram_worker_cls():
    """Return the native Gaudi `BaseSpecWorker` for NGRAM (zero `sgl_kernel` import)."""
    global _GAUDI_NGRAM_WORKER_CLS
    if _GAUDI_NGRAM_WORKER_CLS is not None:
        return _GAUDI_NGRAM_WORKER_CLS

    from sglang.srt.layers.logprob_processor import compute_spec_v2_logprobs
    from sglang.srt.managers.scheduler import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.observability.req_time_stats import set_time_batch
    from sglang.srt.speculative.base_spec_worker import (
        BaseSpecWorker,
        EagleDraftWorkerBase,
    )
    from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
    from sglang.srt.speculative.ngram_info import NgramVerifyInput
    from sglang.srt.speculative.spec_utils import (
        GrammarTree,
        build_grammar_vocab_mask,
        commit_mamba_states_after_verify,
        prepare_mamba_track_for_verify,
        record_stream_for_v2_verify,
    )
    from sglang.srt.utils.async_probe import maybe_detect_inf, maybe_detect_nan

    class GaudiNGRAMWorker(BaseSpecWorker):
        """Native Gaudi2 NGRAM speculative worker implementing `BaseSpecWorker` directly."""

        def alloc_memory_pool(self, **kwargs):
            self.req_to_token_pool, self.token_to_kv_pool_allocator = (
                self._target_worker.get_memory_pool()
            )
            self.max_batch_size = self.model_runner.max_running_requests
            self._init_preallocated_tensors()

        def __init__(self, server_args, gpu_id: int, ps, nccl_port: int, target_worker):
            self.server_args = server_args
            self.enable_overlap = not server_args.disable_overlap_schedule
            self._target_worker = target_worker
            self.model_runner = target_worker.model_runner
            self.tp_rank = ps.tp_rank
            self.page_size = server_args.page_size
            self.draft_token_num: int = server_args.speculative_num_draft_tokens
            self.max_trie_depth: int = server_args.speculative_ngram_max_trie_depth
            self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
            self.topk = server_args.speculative_eagle_topk
            self.speculative_num_steps = server_args.speculative_num_steps
            self.device = server_args.device

            self.adaptive_controller = None
            self._prev_decode_rids: set = set()
            self.grammar_tree_host: Optional[tuple] = None
            self._gaudi_chain_inited: set[tuple[int, int]] = set()

            self.ngram_corpus = NgramCorpus(
                min_bfs_breadth=server_args.speculative_ngram_min_bfs_breadth,
                max_bfs_breadth=server_args.speculative_ngram_max_bfs_breadth,
                match_type=server_args.speculative_ngram_match_type,
                capacity=server_args.speculative_ngram_capacity,
                max_trie_depth=server_args.speculative_ngram_max_trie_depth,
                draft_token_num=server_args.speculative_num_draft_tokens,
                external_sam_budget=server_args.speculative_ngram_external_sam_budget,
                external_corpus_max_tokens=server_args.speculative_ngram_external_corpus_max_tokens,
            )
            if server_args.speculative_ngram_external_corpus_path is not None:
                from sglang.srt.speculative.cpp_ngram.external_corpus import (
                    iter_external_corpus_chunks,
                )

                corpus_path = server_args.speculative_ngram_external_corpus_path
                chunks = list(
                    iter_external_corpus_chunks(
                        corpus_path,
                        target_worker.tokenizer,
                        server_args.speculative_ngram_external_corpus_max_tokens,
                    )
                )
                loaded = self.add_external_corpus(corpus_path, chunks)
                self.commit_corpus_load(corpus_path, loaded)
                logger.info(
                    "Loaded external ngram corpus '%s' (%d tokens).",
                    corpus_path,
                    loaded,
                )

        @property
        def draft_worker(self) -> Optional[EagleDraftWorkerBase]:
            return None

        def clear_cache_pool(self):
            self.ngram_corpus.reset()
            self._prev_decode_rids = set()

        def update_weights_from_tensor(self, recv_req):
            return self.target_worker.update_weights_from_tensor(recv_req)

        def add_external_corpus(
            self, corpus_id: str, token_chunks: list[list[int]]
        ) -> int:
            return self.ngram_corpus.load_external_corpus_named(corpus_id, token_chunks)

        def commit_corpus_load(self, corpus_id: str, loaded_token_count: int) -> None:
            self.ngram_corpus.commit_external_corpus_load(corpus_id, loaded_token_count)

        def remove_external_corpus(self, corpus_id: str) -> None:
            self.ngram_corpus.remove_external_corpus(corpus_id)

        def list_external_corpora(self) -> dict[str, int]:
            return self.ngram_corpus.list_external_corpora()

        def _efficient_concat_last_n(self, seq1: List[int], seq2: List[int], n: int):
            if len(seq2) >= n:
                return seq2[-n:]
            return seq1[-(n - len(seq2)) :] + seq2

        def _init_preallocated_tensors(self):
            max_total_drafts = self.max_batch_size * self.draft_token_num
            max_total_mask_size = (
                self.max_batch_size * self.draft_token_num * self.draft_token_num
            )
            self.draft_tokens = torch.empty(
                (max_total_drafts,), dtype=torch.int64, device=self.device
            )
            self.retrieve_indexes = torch.empty(
                (self.max_batch_size, self.draft_token_num),
                dtype=torch.int64,
                device=self.device,
            )
            self.retrieve_next_token = torch.empty(
                (self.max_batch_size, self.draft_token_num),
                dtype=torch.int64,
                device=self.device,
            )
            self.retrieve_next_sibling = torch.empty(
                (self.max_batch_size, self.draft_token_num),
                dtype=torch.int64,
                device=self.device,
            )
            self.positions = torch.empty(
                (max_total_drafts,), dtype=torch.int64, device=self.device
            )
            self.tree_mask = torch.empty(
                (max_total_mask_size,), dtype=torch.bool, device=self.device
            )

            self.draft_tokens_batch = []
            self.tree_mask_batch = []
            self.retrieve_indexes_batch = []
            self.retrieve_next_token_batch = []
            self.retrieve_next_sibling_batch = []
            self.positions_batch = []
            for bs in range(0, self.max_batch_size + 1):
                self.retrieve_indexes_batch.append(self.retrieve_indexes[:bs, :])
                self.retrieve_next_token_batch.append(self.retrieve_next_token[:bs, :])
                self.retrieve_next_sibling_batch.append(
                    self.retrieve_next_sibling[:bs, :]
                )
                self.positions_batch.append(self.positions[: bs * self.draft_token_num])
                self.draft_tokens_batch.append(
                    self.draft_tokens[: bs * self.draft_token_num]
                )
                self.tree_mask_batch.append(
                    self.tree_mask[: bs * self.draft_token_num * self.draft_token_num]
                )

        def on_verify_complete_cpu(
            self, num_correct_drafts_per_req: list[int], batch_size: int = 0
        ) -> None:
            if self.adaptive_controller is not None:
                self.adaptive_controller.on_verify_complete(num_correct_drafts_per_req)

        def _prepare_draft_tokens(self, batch) -> tuple[np.ndarray, np.ndarray]:
            bs = len(batch.reqs)
            stride = self.draft_token_num
            prev_token_ids, prev_accept_lens = (
                batch.spec_info.accept_tokens,
                batch.spec_info.accept_lens,
            )
            if not prev_token_ids.is_cpu:
                prev_token_ids = prev_token_ids.cpu()
                prev_accept_lens = prev_accept_lens.cpu()
            self.prev_token_ids = prev_token_ids.tolist()
            self.prev_accept_lens = prev_accept_lens.tolist()

            self.ngram_corpus.synchronize()
            req_ids = []
            batch_tokens = []
            total_lens = []
            assert len(batch.reqs) == len(self.prev_accept_lens)
            use_prev_tokens = self.enable_overlap and not batch.grammar_needs_sync()
            for i, req in enumerate(batch.reqs):
                prev_tokens = (
                    self.prev_token_ids[
                        i * stride : i * stride + self.prev_accept_lens[i]
                    ]
                    if use_prev_tokens
                    else []
                )
                check_token = self._efficient_concat_last_n(
                    list(req.origin_input_ids),
                    list(req.output_ids[-self.max_trie_depth :]) + prev_tokens,
                    self.max_trie_depth,
                )
                req_ids.append(req.rid)
                batch_tokens.append(check_token)
                total_lens.append(
                    len(req.origin_input_ids) + len(req.output_ids) + len(prev_tokens)
                )
            req_drafts, mask = self.ngram_corpus.batch_get(
                req_ids, batch_tokens, total_lens
            )
            assert len(req_drafts) == bs * self.draft_token_num, (
                f"{len(req_drafts)=}, {bs=}, {self.draft_token_num=}"
            )
            return req_drafts, mask

        def _prepare_for_speculative_decoding(self, batch):
            if not batch.forward_mode.is_decode():
                return

            bs = len(batch.reqs)
            k = int(self.draft_token_num)
            retrieve_index = self.retrieve_indexes_batch[bs]
            retrieve_next_token = self.retrieve_next_token_batch[bs]
            retrieve_next_sibling = self.retrieve_next_sibling_batch[bs]
            positions = self.positions_batch[bs]
            tree_mask = self.tree_mask_batch[bs]
            draft_tokens = self.draft_tokens_batch[bs]

            req_drafts, mask = self._prepare_draft_tokens(batch)
            draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

            is_linear_chain = int(self.topk) == 1
            if is_linear_chain:
                if batch.has_grammar:
                    tril_np = np.broadcast_to(
                        np.tril(np.ones((k, k), dtype=np.bool_)), (bs, k, k)
                    ).copy()
                    self.grammar_tree_host = (
                        tril_np.reshape(-1).astype(np.int64),
                        req_drafts,
                    )
                else:
                    self.grammar_tree_host = None
                offs = _cached_arange(k, torch.int64, self.device)
                positions.copy_(
                    (
                        batch.seq_lens.to(torch.int64).unsqueeze(1) + offs.unsqueeze(0)
                    ).reshape(-1)
                )
                if (bs, k) not in self._gaudi_chain_inited:
                    retrieve_index.copy_(
                        torch.arange(
                            bs * k, dtype=retrieve_index.dtype, device=self.device
                        ).view(bs, k)
                    )
                    nxt = torch.arange(
                        1, k + 1, dtype=retrieve_next_token.dtype, device=self.device
                    )
                    nxt[-1] = -1
                    retrieve_next_token.copy_(nxt.unsqueeze(0).expand(bs, k))
                    retrieve_next_sibling.fill_(-1)
                    self._gaudi_chain_inited.add((bs, k))
                retrieve_next_token._gaudi_is_linear_chain = True
            else:
                tree_mask.copy_(
                    torch.from_numpy(mask.astype(np.bool_)), non_blocking=True
                )
                self.grammar_tree_host = (
                    (mask, req_drafts) if batch.has_grammar else None
                )
                gaudi_reconstruct_indices_from_tree_mask(
                    tree_mask,
                    batch.seq_lens,
                    positions,
                    retrieve_index,
                    retrieve_next_token,
                    retrieve_next_sibling,
                    bs,
                    k,
                )

            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.input_ids = draft_tokens
            batch.out_cache_loc = gaudi_assign_extend_cache_locs(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=batch.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                end_offset=batch.seq_lens + k,
                batch_size=bs,
                draft_token_num=k,
                device=self.device,
            )
            prepare_mamba_track_for_verify(batch)
            spec_info = NgramVerifyInput(
                draft_token=draft_tokens,
                custom_mask=tree_mask,
                positions=positions,
                retrieve_index=retrieve_index,
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                draft_token_num=k,
            )
            if is_linear_chain:
                spec_info._gaudi_is_linear_chain = True
            batch.spec_info = spec_info

        def _update_ngram_corpus(self, batch):
            batch_tokens = []
            stride = self.draft_token_num
            use_prev_tokens = self.enable_overlap and not batch.grammar_needs_sync()
            for i, req in enumerate(batch.reqs):
                prev_tokens = (
                    self.prev_token_ids[
                        i * stride : i * stride + self.prev_accept_lens[i]
                    ]
                    if use_prev_tokens
                    else []
                )
                put_ids = self._efficient_concat_last_n(
                    list(req.origin_input_ids),
                    list(req.output_ids[-self.max_trie_depth :]) + prev_tokens,
                    self.max_trie_depth,
                )
                batch_tokens.append(put_ids)
            self.ngram_corpus.batch_put(batch_tokens)

        def forward_batch_generation(self, batch, on_publish=None):
            fwd_stream = torch.get_device_module(self.device).current_stream()
            record_stream_for_v2_verify(batch, None, fwd_stream)
            bs = len(batch.reqs)

            set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
            self._prepare_for_speculative_decoding(batch)
            set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)

            accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)
            if batch.forward_mode.is_target_verify():
                batch_result = self.target_worker.forward_batch_generation(
                    batch, is_verify=True
                )
                logits_output, can_run_cuda_graph = (
                    batch_result.logits_output,
                    batch_result.can_run_cuda_graph,
                )

                verify_input = batch.spec_info
                vocab_mask = None
                if batch.has_grammar:
                    mask, req_drafts = self.grammar_tree_host
                    retrieve_next_token_cpu, retrieve_next_sibling_cpu = (
                        _derive_tree_links(mask, bs, self.draft_token_num)
                    )
                    vocab_mask = build_grammar_vocab_mask(
                        reqs=batch.reqs,
                        verify_input=verify_input,
                        tree=GrammarTree.from_host(
                            retrieve_next_token_cpu,
                            retrieve_next_sibling_cpu,
                            torch.from_numpy(req_drafts).to(torch.int64).view(bs, -1),
                        ),
                        sampling_info=batch.sampling_info,
                        device=verify_input.retrieve_next_token.device,
                    )

                maybe_detect_nan(
                    logits_output.next_token_logits, "verify: target model logits"
                )
                maybe_detect_inf(
                    logits_output.next_token_logits, "verify: target model logits"
                )
                predict, accept_lens, accept_index = gaudi_eagle_sample(
                    verify_input, batch, logits_output, vocab_mask
                )
                new_seq_lens = batch.seq_lens + accept_lens
                commit_mamba_states_after_verify(
                    self.target_worker,
                    batch,
                    accept_lens,
                    accept_index,
                    self.draft_token_num,
                )
                accept_tokens = predict[accept_index].flatten()
                next_token_ids = accept_tokens

                num_correct_drafts_per_req = accept_lens - 1
                gaudi_move_accept_tokens_to_target_kvcache(
                    batch,
                    accept_index,
                    num_correct_drafts_per_req,
                    self.token_to_kv_pool_allocator,
                )
                if batch.return_logprob:
                    compute_spec_v2_logprobs(
                        batch,
                        logits_output,
                        predict,
                        accept_index,
                        self.draft_token_num - 1,
                    )

                if on_publish is not None:
                    on_publish(new_seq_lens)

                self._update_ngram_corpus(batch)
                cur_rids = {req.rid for req in batch.reqs}
                departed_rids = self._prev_decode_rids - cur_rids
                if departed_rids:
                    self.ngram_corpus.erase_match_state(list(departed_rids))
                self._prev_decode_rids = cur_rids
                batch.forward_mode = ForwardMode.DECODE
            else:
                batch_result = self.target_worker.forward_batch_generation(batch)
                logits_output, predict, can_run_cuda_graph = (
                    batch_result.logits_output,
                    batch_result.next_token_ids,
                    batch_result.can_run_cuda_graph,
                )
                new_seq_lens = batch.seq_lens.clone()

                accept_tokens = torch.zeros(
                    bs, self.draft_token_num, dtype=torch.int32, device=self.device
                )
                accept_tokens[:, 0] = predict
                accept_tokens = accept_tokens.flatten()
                next_token_ids = predict

                if on_publish is not None:
                    on_publish(new_seq_lens)

            next_draft_input = NgramVerifyInput(
                draft_token_num=self.draft_token_num,
                new_seq_lens=new_seq_lens,
                accept_tokens=accept_tokens,
                accept_lens=accept_lens,
            )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=next_token_ids,
                can_run_cuda_graph=can_run_cuda_graph,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            )

    _GAUDI_NGRAM_WORKER_CLS = GaudiNGRAMWorker
    return _GAUDI_NGRAM_WORKER_CLS


# ── Audited HookRegistry Wrappers (Strictly Gated on `device == "gaudi"`) ─────


def _hook_spec_algo_create_worker(original_fn, self, server_args):
    if server_args.device == "gaudi" and self.is_ngram():
        return _get_gaudi_ngram_worker_cls()
    return original_fn(self, server_args)


def _hook_eagle_sample(
    original_fn,
    verify_input,
    batch,
    logits_output,
    vocab_mask: Optional[torch.Tensor] = None,
):
    if str(batch.device).startswith("gaudi"):
        return gaudi_eagle_sample(verify_input, batch, logits_output, vocab_mask)
    return original_fn(verify_input, batch, logits_output, vocab_mask)


def _hook_handle_ngram(original_fn, server_args):
    if server_args.device != "gaudi":
        return original_fn(server_args)

    # Mirror upstream `_handle_ngram` validation without rejecting `device == "gaudi"`,
    # and default paged HND NGRAM to exact linear-chain breadth=1 when page_size > 1.
    if server_args.max_running_requests is None:
        server_args.max_running_requests = 48
        logger.warning(
            "Max running requests is reset to 48 for speculative decoding. "
            "You can override this by explicitly setting --max-running-requests."
        )

    server_args.enable_mixed_chunk = False
    page_size = int(server_args.page_size or 16)
    if page_size > 1 and int(server_args.speculative_ngram_max_bfs_breadth) > 1:
        logger.info(
            "Gaudi paged HND NGRAM: clamping speculative_ngram_max_bfs_breadth from %d to 1 "
            "(exact linear-chain single-graph verify).",
            server_args.speculative_ngram_max_bfs_breadth,
        )
        server_args.speculative_ngram_max_bfs_breadth = 1
        server_args.speculative_ngram_min_bfs_breadth = 1

    server_args.speculative_eagle_topk = server_args.speculative_ngram_max_bfs_breadth
    if server_args.speculative_num_draft_tokens is None:
        server_args.speculative_num_draft_tokens = 4
        logger.info(
            "Gaudi NGRAM: defaulting speculative_num_draft_tokens=4."
        )
    if server_args.speculative_num_steps is None:
        server_args.speculative_num_steps = max(
            1,
            server_args.speculative_num_draft_tokens
            // max(1, server_args.speculative_eagle_topk),
        )
    if server_args.speculative_ngram_external_corpus_path is not None:
        if server_args.speculative_ngram_external_sam_budget <= 0:
            raise ValueError(
                "--speculative-ngram-external-sam-budget must be positive when "
                "--speculative-ngram-external-corpus-path is set."
            )
        if server_args.speculative_ngram_external_corpus_max_tokens <= 0:
            raise ValueError(
                "--speculative-ngram-external-corpus-max-tokens must be positive when "
                "--speculative-ngram-external-corpus-path is set."
            )
        if (
            server_args.speculative_ngram_external_sam_budget
            > server_args.speculative_num_draft_tokens - 1
        ):
            raise ValueError(
                "speculative_ngram_external_sam_budget must be <= speculative_num_draft_tokens - 1"
            )
    if getattr(server_args, "enable_dp_attention", False):
        raise ValueError(
            "Currently ngram speculative decoding does not support dp attention."
        )


def _hook_mamba_pool_init(original_fn, self, *args, **kwargs):
    """Allocate `MambaPool` speculative intermediate caches on `device='gaudi'`.

    Upstream `MambaPool.__init__` hardcodes `device="cuda"` for
    `intermediate_ssm_state_cache` and `intermediate_conv_window_cache`.
    """
    device = kwargs.get("device")
    spec_tokens = kwargs.get("speculative_num_draft_tokens")
    if device != "gaudi" or spec_tokens is None:
        return original_fn(self, *args, **kwargs)

    # Let upstream initialize base conv/temporal buffers on `gaudi` cleanly.
    base_kwargs = dict(kwargs)
    base_kwargs["speculative_num_draft_tokens"] = None
    original_fn(self, *args, **base_kwargs)

    spec_state_size = int(kwargs["spec_state_size"])
    cache_params = kwargs["cache_params"]
    mamba_layer_ids = kwargs["mamba_layer_ids"]
    num_mamba_layers = len(mamba_layer_ids)
    conv_state_shape = cache_params.shape.conv
    temporal_state_shape = cache_params.shape.temporal
    conv_dtype = cache_params.dtype.conv
    ssm_dtype = cache_params.dtype.temporal
    k = int(spec_tokens)

    intermediate_ssm = torch.zeros(
        size=(
            num_mamba_layers,
            spec_state_size + 1,
            k,
            temporal_state_shape[0],
            temporal_state_shape[1],
            temporal_state_shape[2],
        ),
        dtype=ssm_dtype,
        device=device,
    )
    # Allocate in GaudiRT native FCD-first conv layout [L, S, K, W-1, D].
    intermediate_conv = []
    for cs in conv_state_shape:
        d0, d1 = int(cs[0]), int(cs[1])
        win_len, dim = (d1, d0) if d0 > d1 else (d0, d1)
        intermediate_conv.append(
            torch.zeros(
                size=(num_mamba_layers, spec_state_size + 1, k, win_len, dim),
                dtype=conv_dtype,
                device=device,
            )
        )
    self._intermediate_conv_window_phys = intermediate_conv
    self.mamba_cache = self.SpeculativeState(
        conv=self.mamba_cache.conv,
        temporal=self.mamba_cache.temporal,
        intermediate_ssm=intermediate_ssm,
        intermediate_conv_window=intermediate_conv,
        replayssm_d=self.mamba_cache.replayssm_d,
        replayssm_k=self.mamba_cache.replayssm_k,
        replayssm_g=self.mamba_cache.replayssm_g,
        replayssm_rawv=self.mamba_cache.replayssm_rawv,
        replayssm_rawk=self.mamba_cache.replayssm_rawk,
        replayssm_beta=self.mamba_cache.replayssm_beta,
    )
    gb = 1024**3
    logger.info(
        "Gaudi MambaPool speculative cache allocated: intermediate_ssm=%.2f GB, "
        "intermediate_conv=%.2f GB (spec_state_size=%d, K=%d)",
        intermediate_ssm.numel() * intermediate_ssm.element_size() / gb,
        sum(t.numel() * t.element_size() for t in intermediate_conv) / gb,
        spec_state_size,
        k,
    )


def _hook_assign_req_to_token_pool_func(
    original_fn,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    batch_size: int,
):
    if _is_gaudi_tensor(req_to_token):
        return gaudi_assign_req_to_token_pool(
            req_pool_indices,
            req_to_token,
            start_offset,
            end_offset,
            out_cache_loc,
            batch_size,
        )
    return original_fn(
        req_pool_indices,
        req_to_token,
        start_offset,
        end_offset,
        out_cache_loc,
        batch_size,
    )


def _hook_assign_extend_cache_locs_func(
    original_fn,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
    device,
):
    if _is_gaudi_tensor(req_to_token) or str(device).startswith("gaudi"):
        return gaudi_assign_extend_cache_locs(
            req_pool_indices,
            req_to_token,
            start_offset,
            end_offset,
            batch_size,
            draft_token_num,
            device,
        )
    return original_fn(
        req_pool_indices,
        req_to_token,
        start_offset,
        end_offset,
        batch_size,
        draft_token_num,
        device,
    )


def _hook_fill_bonus_tokens_func(
    original_fn,
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    accept_stride: int,
    batch_size: int,
):
    if _is_gaudi_tensor(accept_tokens):
        return gaudi_fill_bonus_tokens(
            accept_tokens, accept_lens, bonus_tokens, accept_stride, batch_size
        )
    return original_fn(
        accept_tokens, accept_lens, bonus_tokens, accept_stride, batch_size
    )


def _hook_fill_accept_out_cache_loc_func(
    original_fn,
    accept_index: torch.Tensor,
    out_cache_loc: torch.Tensor,
    accept_out_cache_loc: torch.Tensor,
    size: int,
):
    if _is_gaudi_tensor(accept_index) or _is_gaudi_tensor(out_cache_loc):
        return gaudi_fill_accept_out_cache_loc(
            accept_index, out_cache_loc, accept_out_cache_loc, size
        )
    return original_fn(accept_index, out_cache_loc, accept_out_cache_loc, size)


def _hook_move_accept_tokens_to_target_kvcache(
    original_fn,
    batch,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    token_to_kv_pool_allocator,
):
    if _is_gaudi_tensor(accept_index) or str(batch.device).startswith("gaudi"):
        return gaudi_move_accept_tokens_to_target_kvcache(
            batch, accept_index, num_correct_drafts, token_to_kv_pool_allocator
        )
    return original_fn(
        batch, accept_index, num_correct_drafts, token_to_kv_pool_allocator
    )


def _hook_verify_tree_greedy_func(
    original_fn,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    target_predict: torch.Tensor,
    topk: int = -1,
):
    if _is_gaudi_tensor(candidates):
        return gaudi_verify_tree_greedy(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            target_predict=target_predict,
            topk=topk,
        )
    return original_fn(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrieve_index=retrieve_index,
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        target_predict=target_predict,
        topk=topk,
    )


def _hook_build_tree_kernel_efficient(original_fn, *args, **kwargs):
    # First arg is `bonus_tokens`.
    bonus = args[0] if args else kwargs.get("bonus_tokens")
    if _is_gaudi_tensor(bonus):
        return gaudi_build_tree_kernel_efficient(*args, **kwargs)
    return original_fn(*args, **kwargs)


def _hook_chain_speculative_sampling_triton(original_fn, **kwargs):
    if _is_gaudi_tensor(kwargs.get("candidates")):
        return gaudi_speculative_sampling(use_rejection_sampling=True, **kwargs)
    return original_fn(**kwargs)


def _hook_gather_spec_extras(
    original_fn,
    indices: torch.Tensor,
    topk_p_buf: torch.Tensor,
    topk_index_buf: torch.Tensor,
    output_tokens_buf: torch.Tensor,
    hidden_states_buf: Optional[torch.Tensor],
):
    if _is_gaudi_tensor(indices) or _is_gaudi_tensor(topk_p_buf):
        return gaudi_gather_spec_extras(
            indices, topk_p_buf, topk_index_buf, output_tokens_buf, hidden_states_buf
        )
    return original_fn(
        indices, topk_p_buf, topk_index_buf, output_tokens_buf, hidden_states_buf
    )


def _hook_prepare_for_draft(
    original_fn,
    draft_input,
    req_to_token_pool,
    batch,
    cuda_graph_runner,
    draft_model_runner,
    topk: int,
    num_steps: int,
):
    if not str(batch.device).startswith("gaudi"):
        return original_fn(
            draft_input,
            req_to_token_pool,
            batch,
            cuda_graph_runner,
            draft_model_runner,
            topk,
            num_steps,
        )

    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
    )

    if not batch.forward_mode.is_idle():
        bs = len(batch.seq_lens)
        page_size = batch.token_to_kv_pool_allocator.page_size
        if page_size == 1 or topk == 1:
            batch.out_cache_loc = torch.empty(
                (bs * topk * num_steps,),
                dtype=torch.int64,
                device=batch.device,
            )
            gaudi_assign_draft_cache_locs_contiguous(
                batch.req_pool_indices,
                req_to_token_pool.req_to_token,
                batch.seq_lens,
                batch.out_cache_loc,
                req_to_token_pool.req_to_token.shape[1],
                topk,
                num_steps,
            )
        else:
            return original_fn(
                draft_input,
                req_to_token_pool,
                batch,
                cuda_graph_runner,
                draft_model_runner,
                topk,
                num_steps,
            )

    draft_input.num_tokens_per_req = topk
    draft_input.num_tokens_for_logprob_per_req = topk
    capture_mode = (
        CaptureHiddenMode.NULL
        if draft_model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.LAST
    )
    draft_input.positions = batch.seq_lens.repeat_interleave(topk, dim=0)
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=False,
    )
    can_cuda_graph = cuda_graph_runner and cuda_graph_runner.can_run_graph(
        forward_batch
    )
    return forward_batch, can_cuda_graph


def _hook_draft_factory_create_decode(original_fn, self):
    if self.draft_model_runner.device == "gaudi":
        if self.speculative_num_steps <= 1:
            return None
        from sglang_gaudirt.attention import GaudiMultiStepDraftBackend

        return GaudiMultiStepDraftBackend(
            self.draft_model_runner, self.topk, self.speculative_num_steps
        )
    return original_fn(self)


def _hook_draft_factory_create_extend(original_fn, self):
    if self.draft_model_runner.device == "gaudi":
        from sglang_gaudirt.attention import GaudiAttnBackend

        return GaudiAttnBackend(self.draft_model_runner)
    return original_fn(self)


def _hook_eagle_draft_init_lm_head(original_fn, self):
    """Redirect hardcoded `torch.cuda.{empty_cache,synchronize}` inside upstream MTP/EAGLE
    `set_embed_and_head` methods cleanly to `torch.gaudi` (model-agnostic)."""
    if self.device != "gaudi":
        return original_fn(self)
    orig_empty = torch.cuda.empty_cache
    orig_sync = torch.cuda.synchronize
    torch.cuda.empty_cache = torch.gaudi.empty_cache
    torch.cuda.synchronize = torch.gaudi.synchronize
    try:
        return original_fn(self)
    finally:
        torch.cuda.empty_cache = orig_empty
        torch.cuda.synchronize = orig_sync


def _hook_eagle_draft_capture_graphs(original_fn, self):
    """Capture Gaudi2 single-graph draft decode & draft-extend runners."""
    if self.device != "gaudi":
        return original_fn(self)

    from sglang.srt.environ import envs
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.model_executor.runner import get_batch_sizes_to_capture
    from sglang.srt.utils.common import get_available_gpu_memory, log_info_on_rank0
    from sglang_gaudirt.graph_runner import _make_gaudi_draft_graph_runners

    self.cuda_graph_runner = None
    self.cuda_graph_runner_for_draft_extend = None

    if check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
        return

    GaudiDraftGraphRunner, GaudiDraftExtendGraphRunner = (
        _make_gaudi_draft_graph_runners()
    )
    decode_backend = self.server_args.cuda_graph_config.decode.backend
    capture_bs, _ = get_batch_sizes_to_capture(self.draft_runner)

    if self.speculative_num_steps > 1 and self.draft_attn_backend is not None:
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            f"Capture Gaudi draft decode graph begin. backend={decode_backend}, "
            f"num_tokens_per_req={self.topk}, bs={capture_bs}, "
            f"avail mem={before_mem:.2f} GB",
        )
        self.cuda_graph_runner = GaudiDraftGraphRunner(self)
        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            "Capture Gaudi draft decode graph end. "
            f"elapsed={time.perf_counter() - tic:.2f} s, "
            f"mem usage={(before_mem - after_mem):.2f} GB, "
            f"avail mem={after_mem:.2f} GB.",
        )

    if (
        self.draft_extend_attn_backend is not None
        and not envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
    ):
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            f"Capture Gaudi draft extend graph begin. backend={decode_backend}, "
            f"num_tokens_per_req={self.speculative_num_draft_tokens}, "
            f"bs={capture_bs}, avail mem={before_mem:.2f} GB",
        )
        self.cuda_graph_runner_for_draft_extend = GaudiDraftExtendGraphRunner(self)
        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            "Capture Gaudi draft extend graph end. "
            f"elapsed={time.perf_counter() - tic:.2f} s, "
            f"mem usage={(before_mem - after_mem):.2f} GB, "
            f"avail mem={after_mem:.2f} GB.",
        )


def register_gaudi_speculative_hooks() -> None:
    """Register all audited Gaudi speculative `HookRegistry` entries."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    hooks = [
        ("sglang.srt.arg_groups.speculative_hook._handle_ngram", _hook_handle_ngram),
        (
            "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.create_worker",
            _hook_spec_algo_create_worker,
        ),
        (
            "sglang.srt.speculative.eagle_utils.eagle_sample",
            _hook_eagle_sample,
        ),
        (
            "sglang.srt.speculative.eagle_worker_common.eagle_sample",
            _hook_eagle_sample,
        ),
        ("sglang.srt.mem_cache.memory_pool.MambaPool.__init__", _hook_mamba_pool_init),
        (
            "sglang.srt.mem_cache.allocation.assign_req_to_token_pool_func",
            _hook_assign_req_to_token_pool_func,
        ),
        (
            "sglang.kernels.ops.speculative.cache_locs.assign_extend_cache_locs_func",
            _hook_assign_extend_cache_locs_func,
        ),
        (
            "sglang.kernels.ops.speculative.eagle.fill_bonus_tokens_func",
            _hook_fill_bonus_tokens_func,
        ),
        (
            "sglang.srt.speculative.eagle_worker_common.fill_bonus_tokens_func",
            _hook_fill_bonus_tokens_func,
        ),
        (
            "sglang.kernels.ops.speculative.eagle.fill_accept_out_cache_loc_func",
            _hook_fill_accept_out_cache_loc_func,
        ),
        (
            "sglang.srt.speculative.spec_utils.move_accept_tokens_to_target_kvcache",
            _hook_move_accept_tokens_to_target_kvcache,
        ),
        (
            "sglang.srt.speculative.eagle_worker_common.move_accept_tokens_to_target_kvcache",
            _hook_move_accept_tokens_to_target_kvcache,
        ),
        (
            "sglang.srt.speculative.eagle_utils.verify_tree_greedy_func",
            _hook_verify_tree_greedy_func,
        ),
        (
            "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient",
            _hook_build_tree_kernel_efficient,
        ),
        (
            "sglang.srt.speculative.eagle_worker_common.build_tree_kernel_efficient",
            _hook_build_tree_kernel_efficient,
        ),
        (
            "sglang.kernels.ops.speculative.reject_sampling.chain_speculative_sampling_triton",
            _hook_chain_speculative_sampling_triton,
        ),
        (
            "sglang.kernels.ops.speculative.gather_spec_extras.gather_spec_extras",
            _hook_gather_spec_extras,
        ),
        (
            "sglang.srt.managers.overlap_utils.gather_spec_extras",
            _hook_gather_spec_extras,
        ),
        (
            "sglang.srt.speculative.eagle_worker_common.prepare_for_draft",
            _hook_prepare_for_draft,
        ),
        (
            "sglang.srt.speculative.eagle_worker_v2.prepare_for_draft",
            _hook_prepare_for_draft,
        ),
        (
            "sglang.srt.speculative.draft_utils.DraftBackendFactory.create_decode_backend",
            _hook_draft_factory_create_decode,
        ),
        (
            "sglang.srt.speculative.draft_utils.DraftBackendFactory.create_draft_extend_backend",
            _hook_draft_factory_create_extend,
        ),
        (
            "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.init_lm_head",
            _hook_eagle_draft_init_lm_head,
        ),
        (
            "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._capture_cuda_graphs",
            _hook_eagle_draft_capture_graphs,
        ),
    ]
    for target, fn in hooks:
        HookRegistry.register(target, fn, HookType.AROUND)
