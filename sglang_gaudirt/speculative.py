# SPDX-License-Identifier: Apache-2.0
"""Gaudi speculative decoding operators and SGLang release integration."""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# Request slots and draft verification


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
    torch.ops.gaudi.row_span_scatter_(
        out_cache_loc,
        req_pool_indices[:batch_size],
        start_offset[:batch_size],
        end_offset[:batch_size],
        req_to_token,
    )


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
    """Compute positions and retrieval links from a flattened `[bs, K, K]` bool tree mask.

    Derives depth, parent, first child, and next sibling solely from the strict
    lower-triangular ancestor matrix ``ancestors[i, j] = mask[i, j] & (j < i)``,
    matching upstream's tree-mask contract including empty/padding rows.
    """
    bs = int(batch_size)
    k = int(draft_token_num)
    if bs <= 0 or k <= 0:
        return
    dev = positions.device
    mask_3d = tree_mask.view(bs, k, k).bool()
    node = torch.arange(k, device=dev, dtype=torch.int32)
    earlier = node[:, None] > node[None, :]  # [k, k]: entry [i, j] is (j < i)
    ancestors = mask_3d & earlier.unsqueeze(0)  # [bs, k, k]
    ancestors_i = ancestors.to(torch.int32)

    depths = ancestors_i.sum(dim=-1).to(torch.int64)
    pos_2d = verified_seq_len[:bs].to(torch.int64).unsqueeze(1) + depths
    positions[: bs * k].copy_(pos_2d.reshape(-1).to(positions.dtype))

    idx_2d = torch.arange(bs * k, dtype=retrive_index.dtype, device=dev).view(bs, k)
    has_anc = ancestors.any(dim=-1)
    parent = torch.where(
        has_anc,
        (ancestors_i * node).float().argmax(dim=-1).to(torch.int32),
        -1,
    )

    anc_t = ancestors.transpose(1, 2)  # [bs, k, k]: [b, tid, r]
    has_child = anc_t.any(dim=-1)
    first_child = anc_t.float().argmax(dim=-1)
    next_token = torch.where(has_child, first_child, -1)

    same_parent = (
        (parent[:, :, None] == parent[:, None, :])
        & earlier.T.unsqueeze(0)
        & (parent[:, :, None] >= 0)
    )
    has_sibling = same_parent.any(dim=-1)
    first_sibling = same_parent.float().argmax(dim=-1)
    next_sibling = torch.where(has_sibling, first_sibling, -1)

    if retrive_index.ndim == 1:
        retrive_index[: bs * k].copy_(idx_2d.reshape(-1))
        retrive_next_token[: bs * k].copy_(
            next_token.reshape(-1).to(retrive_next_token.dtype)
        )
        retrive_next_sibling[: bs * k].copy_(
            next_sibling.reshape(-1).to(retrive_next_sibling.dtype)
        )
    else:
        retrive_index[:bs, :k].copy_(idx_2d)
        retrive_next_token[:bs, :k].copy_(next_token.to(retrive_next_token.dtype))
        retrive_next_sibling[:bs, :k].copy_(
            next_sibling.to(retrive_next_sibling.dtype)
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
    fill_prefix_mask: bool = True,
):
    """Build EAGLE/NEXTN/STANDALONE verify tree metadata on Gaudi (zero Triton/sgl_kernel)."""
    bs = int(seq_lens.numel())
    k = int(num_verify_tokens)
    dev = seq_lens.device

    draft_tokens_out = torch.cat(
        (bonus_tokens.unsqueeze(1), draft_tokens), dim=1
    ).flatten()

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
        retrieve_next_token._gaudi_is_linear_chain = True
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


def gaudi_eagle_sample(
    verify_input,
    batch,
    logits_output,
    grammar_mask=None,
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

    if grammar_mask is not None:
        grammar_mask.apply(next_token_logits)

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


def _hook_eagle_sample(original_fn, verify_input, batch, logits_output, grammar_mask=None,
                       uno_target_max_top_k=None, *, watermark_state=None,
                       watermark_full_mask=True, simulated_acc_len=None,
                       simulated_acc_len_rng=None, sparse_bonus_argmax=False, local_keys=None):
    # Keep upstream grammar, watermarking and verification orchestration. Its
    # target-only sampling operator is absent on Gaudi in SGLang 1.0.0.
    if (str(batch.device).startswith("gaudi") and batch.sampling_info is not None
            and not batch.sampling_info.is_all_greedy
            and uno_target_max_top_k is None and watermark_state is None
            and simulated_acc_len is None and simulated_acc_len_rng is None
            and not sparse_bonus_argmax and local_keys is None
            and logits_output.next_token_logits_vocab_shard is None):
        return gaudi_eagle_sample(verify_input, batch, logits_output, grammar_mask)
    return original_fn(
        verify_input, batch, logits_output, grammar_mask, uno_target_max_top_k,
        watermark_state=watermark_state, watermark_full_mask=watermark_full_mask,
        simulated_acc_len=simulated_acc_len, simulated_acc_len_rng=simulated_acc_len_rng,
        sparse_bonus_argmax=sparse_bonus_argmax, local_keys=local_keys,
    )


def _hook_mamba_pool_init(original_fn, self, *, cache_params, device, **kwargs):
    # The upstream pool owns allocation, including speculative and replay
    # state. Gaudi conv kernels require independent dense draft windows.
    if str(device).startswith("gaudi") and kwargs.get("speculative_num_draft_tokens") is not None:
        shape = replace(cache_params.shape, disable_conv_window_dedup=True)
        cache_params = replace(cache_params, shape=shape)
    return original_fn(self, cache_params=cache_params, device=device, **kwargs)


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
    )


def _hook_build_tree_kernel_efficient(original_fn, *args, **kwargs):
    # First arg is `bonus_tokens`.
    bonus = args[0] if args else kwargs.get("bonus_tokens")
    if _is_gaudi_tensor(bonus):
        return gaudi_build_tree_kernel_efficient(*args, **kwargs)
    return original_fn(*args, **kwargs)


def _hook_chain_speculative_sampling_triton(original_fn, *args, **kwargs):
    candidates = args[3] if len(args) > 3 else kwargs.get("candidates")
    if _is_gaudi_tensor(candidates):
        if kwargs.pop("block_verification", False):
            raise NotImplementedError("Gaudi chain sampling requires token-wise verification")
        return gaudi_speculative_sampling(*args, use_rejection_sampling=True, **kwargs)
    return original_fn(*args, **kwargs)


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


def _hook_assign_draft_cache_locs(original_fn, req_pool_indices, req_to_token, seq_lens,
                                  out_cache_loc, topk, num_cols, positions=None, mrope=None):
    if not _is_gaudi_tensor(req_to_token):
        return original_fn(req_pool_indices, req_to_token, seq_lens, out_cache_loc,
                           topk, num_cols, positions, mrope)
    gaudi_assign_draft_cache_locs_contiguous(
        req_pool_indices, req_to_token, seq_lens, out_cache_loc, req_to_token.shape[1],
        topk, num_cols,
    )
    if positions is not None:
        positions.copy_(seq_lens)
    if mrope is not None:
        mrope.copy_(seq_lens)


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


def register_gaudi_speculative_hooks() -> None:
    """Register all audited Gaudi speculative `HookRegistry` entries."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    hooks = [
        (
            "sglang.kernels.ops.speculative.cache_locs.assign_draft_cache_locs_contiguous_func",
            _hook_assign_draft_cache_locs,
        ),
        (
            "sglang.srt.speculative.eagle_utils.eagle_sample",
            _hook_eagle_sample,
        ),
        ("sglang.srt.mem_cache.memory_pool.MambaPool.__init__", _hook_mamba_pool_init),
        (
            "sglang.srt.mem_cache.allocation.assign_req_to_token_pool_func",
            _hook_assign_req_to_token_pool_func,
        ),
        (
            "sglang.kernels.ops.speculative.eagle.fill_bonus_tokens_func",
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
            "sglang.kernels.ops.speculative.spec_tree.verify_tree_greedy_func",
            _hook_verify_tree_greedy_func,
        ),
        (
            "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient",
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
            "sglang.srt.speculative.draft_utils.DraftBackendFactory.create_decode_backend",
            _hook_draft_factory_create_decode,
        ),
        (
            "sglang.srt.speculative.draft_utils.DraftBackendFactory.create_draft_extend_backend",
            _hook_draft_factory_create_extend,
        ),
    ]
    for target, fn in hooks:
        HookRegistry.register(target, fn, HookType.AROUND)
