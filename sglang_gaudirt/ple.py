"""GaudiRT OOT support for host-offloaded PLE (Per-Layer Embedding) + dilated short conv1d."""

from __future__ import annotations

import gaudirt
import torch


def find_ple_layers(model: torch.nn.Module) -> list:
    """Return all PLE modules present in *model* in deterministic order."""
    layers = []
    for mod in model.modules():
        if (
            hasattr(mod, "ple_embedding")
            and hasattr(mod, "conv1d")
            and hasattr(mod, "short_conv_dilation")
        ):
            layers.append(mod)
    return layers


def _stage_dilated_conv_weight(ple) -> torch.Tensor:
    """Convert depthwise dilated conv1d [C, 1, K] (dilation=D) into dense [W_eff, C] FP32."""
    w = ple.conv1d.weight.detach()
    c, _, k = w.shape
    d = int(ple.short_conv_dilation)
    w_eff = (k - 1) * d + 1
    if w_eff > 10:
        raise ValueError(
            f"GaudiRT PLE short_conv effective width {w_eff} (k={k}, dilation={d}) exceeds max 10"
        )
    dense = torch.zeros((w_eff, c), dtype=torch.float32, device="cpu")
    w_cpu = w[:, 0, :].to(device="cpu", dtype=torch.float32)
    for j in range(k):
        dense[j * d].copy_(w_cpu[:, j])
    return gaudirt.mark_static(dense.to(device=w.device).contiguous())


def prepare_model_ple_static_bindings(model: torch.nn.Module) -> list:
    """Pre-stage static FP32 dilated conv weights and CPU hash tables for PLE layers."""
    ple_layers = find_ple_layers(model)
    if not ple_layers:
        return []
    for ple in ple_layers:
        ple._gaudirt_conv_weight_t = _stage_dilated_conv_weight(ple)
        ple._oot_precomputed_embeddings = None
        ple._gaudirt_dec_cidx = None
        emb = ple.ple_embedding
        emb._gaudirt_multipliers_cpu = emb.layer_multipliers.detach().to(device="cpu", dtype=torch.long).contiguous()
        emb._gaudirt_vocab_sizes_cpu = emb.ngram_heads_vocab_sizes.detach().to(device="cpu", dtype=torch.long).contiguous()
        emb._gaudirt_offsets_cpu = emb.ngram_heads_offsets.detach().to(device="cpu", dtype=torch.long).contiguous()
        ws = getattr(emb.ngram_embedding, "weight_scale", None)
        emb._gaudirt_scale_cpu = ws.detach().to(device="cpu", dtype=torch.float32) if ws is not None else None
    return ple_layers


def _shift_right_ignore_eos_cpu(tensor: torch.Tensor, n: int, eos_token_id: int) -> torch.Tensor:
    if n == 0:
        return tensor
    batch_size, seq_len = tensor.shape
    idx = torch.arange(seq_len, dtype=torch.long)
    eos_mask = tensor == eos_token_id
    eos_pos = torch.where(eos_mask, idx, -1)
    prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat(
        [torch.full((batch_size, 1), -1, dtype=torch.long), prev_eos_inclusive[:, :-1]],
        dim=1,
    )
    segment_start = prev_eos + 1
    pos_in_segment = idx.unsqueeze(0) - segment_start
    src_idx = idx - n
    gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
    shifted = tensor.gather(dim=1, index=gather_idx)
    valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
    return torch.where(valid_mask, shifted, torch.full((), eos_token_id, dtype=torch.long))


def _hash_contexts_cpu(emb, contexts_cpu: torch.Tensor) -> torch.Tensor:
    ngram_size = int(emb.ngram_size)
    eos_id = int(emb.eos_token_id)
    shifted_tokens = [contexts_cpu]
    for shift in range(1, ngram_size):
        shifted_tokens.append(_shift_right_ignore_eos_cpu(contexts_cpu, shift, eos_id))
    multipliers = emb._gaudirt_multipliers_cpu
    vocab_sizes = emb._gaudirt_vocab_sizes_cpu
    offsets = emb._gaudirt_offsets_cpu
    blocks = []
    for ngram in range(2, ngram_size + 1):
        ngram_idx = ngram - 2
        start_idx = ngram_idx * int(emb.heads_per_ngram)
        end_idx = start_idx + int(emb.heads_per_ngram)
        mix = shifted_tokens[0] * multipliers[0]
        for pos in range(1, ngram):
            mix = torch.bitwise_xor(mix, shifted_tokens[pos] * multipliers[pos])
        head_vocab_sizes = vocab_sizes[start_idx:end_idx]
        head_offsets = offsets[start_idx:end_idx]
        ngram_ids = torch.remainder(mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
        ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
        blocks.append(ngram_ids[:, 0])
    return torch.cat(blocks, dim=-1)


def _gather_ple_host_embeddings(ple, ngram_ids_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    emb_mod = ple.ple_embedding.ngram_embedding
    weight = emb_mod.weight
    v_start = int(emb_mod.shard_indices.org_vocab_start_index)
    v_end = int(emb_mod.shard_indices.org_vocab_end_index)
    flat_ids = ngram_ids_cpu.reshape(-1)
    valid = (flat_ids >= v_start) & (flat_ids < v_end)
    local_ids = (flat_ids - v_start).clamp_(0, weight.shape[0] - 1)
    if weight.device.type == "cpu":
        rows_cpu = weight[local_ids].to(torch.bfloat16)
        rows_cpu.masked_fill_(~valid.unsqueeze(-1), 0)
        out = rows_cpu.view(*ngram_ids_cpu.shape, -1).to(device=device, non_blocking=False)
    else:
        ids_dev = local_ids.to(device=device)
        rows = weight.index_select(0, ids_dev).to(torch.bfloat16)
        rows = torch.where(valid.to(device=device).unsqueeze(-1), rows, torch.zeros_like(rows))
        out = rows.view(*ngram_ids_cpu.shape, -1)
    if hasattr(emb_mod, "reduce"):
        out = emb_mod.reduce(out)
    elif getattr(emb_mod, "tp_size", 1) > 1:
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    weight_scale = getattr(emb_mod, "weight_scale", None)
    if weight_scale is not None:
        out = out * weight_scale
    return out.flatten(start_dim=-2).contiguous()


def run_ple_pre_forward(ple_layers: list, input_ids: torch.Tensor, forward_batch) -> None:
    """Compute host N-gram hashes, update NGramPool history, and stage PLE embeddings on device."""
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool

    if not ple_layers:
        return
    if input_ids is None:
        input_ids = forward_batch.input_ids
    flat_ids = input_ids.reshape(-1)
    total_tokens = int(flat_ids.shape[0])
    device = flat_ids.device
    if total_tokens == 0 or forward_batch.forward_mode.is_idle():
        for ple in ple_layers:
            ple._oot_precomputed_embeddings = torch.empty(
                (0, ple.ple_embed_dim), dtype=torch.bfloat16, device=device
            )
            ple._gaudirt_dec_cidx = torch.empty((0,), dtype=torch.int32, device=device)
        return

    pool = get_req_to_token_pool()
    ngram_size = int(ple_layers[0].ple_embedding.ngram_size)
    eos_id = int(ple_layers[0].ple_embedding.eos_token_id)
    ctx_len = ngram_size - 1
    is_decode = bool(forward_batch.forward_mode.is_decode())

    ids_cpu = flat_ids.to(device="cpu", dtype=torch.long)
    if is_decode:
        seq_count = total_tokens
        lengths_list = [1] * seq_count
    else:
        ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if ext_lens is None:
            lengths_list = forward_batch.extend_seq_lens.to(device="cpu", dtype=torch.long).tolist()
        elif isinstance(ext_lens, torch.Tensor):
            lengths_list = ext_lens.tolist()
        else:
            lengths_list = [int(x) for x in ext_lens]
        seq_count = len(lengths_list)

    mamba_idx_dev = pool.get_mamba_indices(forward_batch.req_pool_indices[:seq_count])
    state_idx_cpu = mamba_idx_dev.to(device="cpu", dtype=torch.long)

    # Read current N-gram history from NGramPool (CPU or device) and build [T, ngram_size] windows.
    ngram_pool = getattr(pool, "ngram_pool", None)
    if ngram_pool is not None and ngram_pool.context is not None:
        hist_tensor = ngram_pool.context
        if hist_tensor.device.type == "cpu":
            history_cpu = hist_tensor.index_select(0, state_idx_cpu).clone()
        else:
            history_cpu = pool.get_ngram_context(mamba_idx_dev.to(dtype=torch.long)).to(device="cpu", dtype=torch.long)
    else:
        history_cpu = torch.full((seq_count, ctx_len), eos_id, dtype=torch.long)

    windows = torch.empty((total_tokens, ngram_size), dtype=torch.long)
    next_history = torch.empty((seq_count, ctx_len), dtype=torch.long)
    tok_pos = 0
    for r in range(seq_count):
        seg_len = int(lengths_list[r])
        h = history_cpu[r]
        if seg_len <= 0:
            next_history[r].copy_(h)
            continue
        seq_toks = ids_cpu[tok_pos : tok_pos + seg_len]
        full_seq = torch.cat([h, seq_toks], dim=0)
        windows[tok_pos : tok_pos + seg_len].copy_(full_seq.unfold(0, ngram_size, 1))
        next_history[r].copy_(full_seq[-ctx_len:])
        tok_pos += seg_len
    if tok_pos < total_tokens:
        windows[tok_pos:].fill_(eos_id)

    # Commit updated N-gram history back into NGramPool.
    if ngram_pool is not None and ngram_pool.context is not None:
        if ngram_pool.context.device.type == "cpu":
            ngram_pool.context[state_idx_cpu] = next_history
        else:
            pool.set_ngram_context(mamba_idx_dev.to(dtype=torch.long), next_history)

    dec_cidx_dev = state_idx_cpu.to(device=device, dtype=torch.int32).contiguous() if is_decode else None
    for ple in ple_layers:
        ngram_ids_cpu = _hash_contexts_cpu(ple.ple_embedding, windows)
        ple._oot_precomputed_embeddings = _gather_ple_host_embeddings(ple, ngram_ids_cpu, device)
        ple._gaudirt_dec_cidx = dec_cidx_dev


def gaudirt_ple_short_conv(ple, x: torch.Tensor, forward_batch) -> torch.Tensor:
    """Execute PLE dilated-3 k=4 depthwise causal conv1d + SiLU on Gaudi2 TPC."""
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_req_to_token_pool

    pool = get_req_to_token_pool()
    conv_state = pool.short_conv_layer_cache(ple.layer_id)
    be = get_attn_backend()
    gdn_be = getattr(be, "linear_attn_backend", be)
    pad_id = int(getattr(gdn_be, "pad_slot_id", 0))
    if forward_batch.forward_mode.is_decode():
        return torch.ops.gaudirt._causal_conv1d_update_validated(
            x,
            conv_state,
            ple._gaudirt_conv_weight_t,
            None,
            ple._gaudirt_dec_cidx,
            True,
            pad_id,
        )
    return torch.ops.gaudirt._causal_conv1d_fn_validated(
        x,
        conv_state,
        ple._gaudirt_conv_weight_t,
        None,
        gdn_be._ext_qsl,
        gdn_be._ext_cidx,
        gdn_be._ext_hinit,
        True,
        pad_id,
    )
