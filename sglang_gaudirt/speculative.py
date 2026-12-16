# SPDX-License-Identifier: Apache-2.0
"""Gaudi speculative decoding operators and SGLang release integration."""
from __future__ import annotations

import logging
from typing import Optional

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
    """Vectorized zero-sync ragged gather of `[batch_size * draft_token_num]` KV cache slots.

    Packs each request `b`'s `(end_offset[b] - start_offset[b])` slots contiguously at
    `cumsum(lens)[b]` and zero-pads trailing lanes, matching Triton
    `assign_extend_cache_locs` for both uniform and ragged verify layouts.
    """
    bs = int(batch_size)
    width = int(draft_token_num)
    if bs <= 0 or width <= 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    out_size = bs * width
    pool_len = int(req_to_token.shape[1])
    starts = start_offset[:bs].to(torch.int64)
    ends = end_offset[:bs].to(torch.int64)
    lens = (ends - starts).clamp_min(0)
    cum_ends = torch.cumsum(lens, dim=0)
    cum_starts = cum_ends - lens
    pos = _cached_arange(out_size, torch.int64, device)
    req_idx = torch.searchsorted(cum_ends, pos, right=True)
    valid = req_idx < bs
    safe_req = req_idx.clamp(max=bs - 1)
    within = pos - cum_starts[safe_req]
    rows = req_pool_indices[:bs].to(torch.int64)[safe_req]
    cols = (starts[safe_req] + within).clamp(0, pool_len - 1)
    flat_idx = rows * pool_len + cols
    gathered = req_to_token.reshape(-1).index_select(0, flat_idx).to(torch.int64)
    return torch.where(valid, gathered, torch.zeros_like(gathered)).contiguous()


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

    # General topk > 1 tree construction on device (0 host sync, 0 CPU fallback).
    sel_i32 = (
        top_scores_index.reshape(bs, k - 1).to(torch.int32).contiguous()
        if k > 1
        else None
    )
    par_i32 = (
        parent_list.reshape(bs, -1).to(torch.int32).contiguous()
        if parent_list is not None and parent_list.numel() > 0
        else None
    )
    sl_i32 = seq_lens.reshape(bs).to(torch.int32).contiguous()
    pos_i32 = torch.empty((bs, k), dtype=torch.int32, device=dev)
    ridx_i32 = torch.empty((bs, k), dtype=torch.int32, device=dev)
    rnxt_i32 = torch.empty((bs, k), dtype=torch.int32, device=dev)
    rsib_i32 = torch.empty((bs, k), dtype=torch.int32, device=dev)
    mask_out = (
        None
        if tree_mask_buf is not None
        else torch.empty((bs * k * k,), dtype=torch.bool, device=dev)
    )
    torch.ops.gaudi.build_verify_tree_out(
        sel_i32,
        par_i32,
        sl_i32,
        int(topk),
        int(spec_steps),
        k,
        pos_i32,
        ridx_i32,
        rnxt_i32,
        rsib_i32,
        mask_out,
    )
    positions[: bs * k].copy_(pos_i32.reshape(-1).to(torch.int64))
    tree_mask = tree_mask_buf if tree_mask_buf is not None else mask_out
    return (
        tree_mask,
        positions,
        ridx_i32.to(torch.int64),
        rnxt_i32.to(torch.int64),
        rsib_i32.to(torch.int64),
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
    """Unified zero-sync device greedy tree/chain verification (1 TPC launch)."""
    bs, k = candidates.shape
    max_accept = int(accept_index.shape[1])
    dev = candidates.device
    if bs == 0 or k == 0 or max_accept == 0:
        return predicts, accept_index, accept_token_num

    out_pred = torch.empty((bs * k,), dtype=torch.int32, device=dev)
    out_aidx = torch.empty((bs, max_accept), dtype=torch.int32, device=dev)
    out_anum = torch.empty((bs,), dtype=torch.int32, device=dev)
    torch.ops.gaudi.verify_tree_greedy_out(
        candidates.to(torch.int32).contiguous(),
        retrieve_index.to(torch.int32).contiguous(),
        retrieve_next_token.to(torch.int32).contiguous(),
        retrieve_next_sibling.to(torch.int32).contiguous(),
        target_predict.to(torch.int32).contiguous(),
        out_pred,
        out_aidx,
        out_anum,
    )
    predicts[: bs * k].copy_(out_pred.to(predicts.dtype))
    accept_index[:bs, :max_accept].copy_(out_aidx.to(accept_index.dtype))
    accept_token_num[:bs].copy_(out_anum.to(accept_token_num.dtype))
    return predicts, accept_index, accept_token_num


def gaudi_top_k_renorm_prob(probs: torch.Tensor, top_k: torch.Tensor) -> torch.Tensor:
    """Pure-VPU device-side Top-K probability renormalization (0 sort, 0 host sync)."""
    if probs.numel() == 0:
        return probs
    orig_dtype = probs.dtype
    bs = int(probs.shape[0])
    p_c = (
        probs.contiguous()
        if orig_dtype in (torch.float32, torch.bfloat16)
        else probs.to(torch.float32).contiguous()
    )
    k_vec = top_k.to(device=p_c.device, dtype=torch.int32).reshape(-1)
    if k_vec.numel() == 1 and bs > 1:
        k_vec = k_vec.expand(bs).contiguous()
    else:
        k_vec = k_vec.contiguous()
    out = torch.empty_like(p_c)
    torch.ops.gaudi.top_k_renorm_prob_out(p_c, k_vec, out)
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def gaudi_top_p_renorm_prob(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Pure-VPU device-side nucleus (Top-P) probability renormalization (0 sort, 0 host sync)."""
    if probs.numel() == 0:
        return probs
    orig_dtype = probs.dtype
    bs = int(probs.shape[0])
    p_c = (
        probs.contiguous()
        if orig_dtype in (torch.float32, torch.bfloat16)
        else probs.to(torch.float32).contiguous()
    )
    tp_vec = top_p.to(device=p_c.device, dtype=torch.float32).reshape(-1)
    if tp_vec.numel() == 1 and bs > 1:
        tp_vec = tp_vec.expand(bs).contiguous()
    else:
        tp_vec = tp_vec.contiguous()
    out = torch.empty_like(p_c)
    torch.ops.gaudi.top_p_renorm_prob_out(p_c, tp_vec, out)
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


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
    block_verification: bool = False,
):
    """Zero-sync device stochastic speculative verify (target-only & rejection sampling)."""
    if block_verification:
        raise NotImplementedError(
            "Gaudi speculative rejection sampling does not support block_verification=True"
        )
    bs, k = candidates.shape
    max_accept = int(accept_index.shape[1])
    dev = candidates.device
    if bs == 0 or k == 0 or max_accept == 0:
        return

    out_pred = torch.empty((bs * k,), dtype=torch.int32, device=dev)
    out_aidx = torch.empty((bs, max_accept), dtype=torch.int32, device=dev)
    out_anum = torch.empty((bs,), dtype=torch.int32, device=dev)
    dp_in = (
        draft_probs.to(torch.float32).contiguous()
        if draft_probs is not None
        else None
    )
    torch.ops.gaudi.verify_tree_sample_out(
        candidates.to(torch.int32).contiguous(),
        retrive_index.to(torch.int32).contiguous(),
        retrive_next_token.to(torch.int32).contiguous(),
        retrive_next_sibling.to(torch.int32).contiguous(),
        uniform_samples.to(torch.float32).contiguous(),
        uniform_samples_for_final_sampling.reshape(bs).to(torch.float32).contiguous(),
        target_probs.to(torch.float32).contiguous(),
        dp_in,
        float(threshold_single),
        float(threshold_acc),
        bool(use_rejection_sampling),
        out_pred,
        out_aidx,
        out_anum,
    )
    predicts[: bs * k].copy_(out_pred.to(predicts.dtype))
    accept_index[:bs, :max_accept].copy_(out_aidx.to(accept_index.dtype))
    accept_token_num[:bs].copy_(out_anum.to(accept_token_num.dtype))


def gaudi_move_accept_tokens_to_target_kvcache(
    batch,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    token_to_kv_pool_allocator,
) -> None:
    """Zero-sync KV relocation for accepted tokens (0-copy for chains, fixed-shape 0-padded for trees)."""
    bs = int(len(batch.seq_lens))
    if bs == 0 or accept_index.numel() == 0:
        return
    width = int(accept_index.shape[1])

    # Fast O(1) zero-sync check: for linear chains (NGRAM max_bfs_breadth=1, EAGLE/MTP topk=1),
    # every accepted token j in [0..num_correct_drafts[b]] sits at accept_index[b, j] == b*k + j,
    # whose out_cache_loc IS ALREADY req_to_token[req[b], seq_len[b] + j] -> 0-copy identity!
    spec_info = getattr(batch, "spec_info", None)
    if getattr(spec_info, "tree_topk", -1) == 1:
        return

    # General tree compaction path (topk > 1): fixed-shape zero-padded device indexing
    # matching upstream MoveAcceptTokensToTargetKVCache (dummy slot 0 -> 0 for -1 entries; 0 sync).
    dev = accept_index.device
    acc_2d = accept_index[:bs, :width]
    valid = acc_2d != -1
    cols = _cached_arange(width, torch.int64, dev).unsqueeze(0)
    rows = batch.req_pool_indices[:bs].to(torch.int64).unsqueeze(1)
    seq = batch.seq_lens[:bs].to(torch.int64).unsqueeze(1)
    req_to_token = batch.req_to_token_pool.req_to_token
    pool_len = int(req_to_token.shape[1])

    tgt_flat = torch.where(
        valid, rows * pool_len + seq + cols, torch.zeros_like(cols)
    ).reshape(-1)
    tgt_raw = req_to_token.reshape(-1).index_select(0, tgt_flat).to(torch.int64)
    valid_flat = valid.reshape(-1)
    zeros_flat = torch.zeros_like(tgt_raw)
    tgt_cache_loc = torch.where(valid_flat, tgt_raw, zeros_flat)

    src_idx = torch.where(
        valid, acc_2d.to(torch.int64), torch.zeros_like(cols)
    ).reshape(-1)
    src_raw = batch.out_cache_loc.index_select(0, src_idx).to(torch.int64)
    src_cache_loc = torch.where(valid_flat, src_raw, zeros_flat)
    token_to_kv_pool_allocator.get_kvcache().move_kv_cache(tgt_cache_loc, src_cache_loc)
