# SPDX-License-Identifier: Apache-2.0
"""Gaudi speculative decoding operators and SGLang release integration."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# Request slots and draft verification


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
