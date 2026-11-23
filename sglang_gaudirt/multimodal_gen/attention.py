"""GaudiRT SDPA and optional block-sparse attention backend for sglang.multimodal_gen."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def _sparse_config() -> tuple[str, float, int, int, int]:
    """Read optional block-sparse SDPA configuration from environment.

    Returns ``(mode, keep_ratio, block_size, min_seq_len, local_window_blocks)``.
    ``mode`` is ``""`` (dense), ``"pooled_topk"``, or ``"radial"``.
    """
    mode = os.environ.get("GAUDIRT_H3_SPARSE_MODE", "").strip().lower()
    if mode in ("", "none", "dense", "off", "0"):
        return ("", 1.0, 128, 0, 1)
    keep = float(os.environ.get("GAUDIRT_H3_SPARSE_KEEP", "0.20"))
    block_size = int(os.environ.get("GAUDIRT_H3_SPARSE_BLOCK_SIZE", "128"))
    min_seq = int(os.environ.get("GAUDIRT_H3_SPARSE_MIN_SEQ", "4096"))
    local_win = int(os.environ.get("GAUDIRT_H3_SPARSE_LOCAL_WINDOW", "1"))
    return (mode, keep, block_size, min_seq, local_win)


def _sdpa_fp8_enabled() -> bool:
    return os.environ.get("GAUDIRT_SDPA_FP8", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_SHARED_POOLED_PRIORS: dict[tuple[int, int, int, torch.dtype, str], torch.Tensor] = {}
_SHARED_POOLED_PRIOR_SINKS: dict[
    tuple[int, int, int, torch.dtype, str], tuple[tuple[int, int], ...]
] = {}
_SHARED_POOLED_PRIOR_KSEL: dict[tuple[int, int, int, torch.dtype, str], int] = {}
_SHARED_POOLED_DENSE_PREFIX: dict[tuple[int, int, int, torch.dtype, str], int] = {}


def _normalize_sink_ranges(
    sink_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None,
    seq_len: int,
) -> tuple[tuple[int, int], ...]:
    if not sink_ranges:
        return ()
    cleaned = sorted(
        (max(0, int(s)), min(int(seq_len), int(e)))
        for s, e in sink_ranges
        if min(int(seq_len), int(e)) > max(0, int(s))
    )
    if not cleaned:
        return ()
    merged: list[tuple[int, int]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return tuple(merged)


def _resolve_dense_prefix_len(
    seq_len: int,
    block_size: int,
    sink_ranges: tuple[tuple[int, int], ...],
) -> int:
    """Block-aligned leading conditioning prefix ``[0, dense_prefix)``.

    Non-video conditioning queries (text, keyframe images, audio) run exact
    dense attention over all KV tokens while video queries run block-sparse
    attention with all sink KV blocks forced into Top-K.
    """
    if not sink_ranges or sink_ranges[0][0] != 0:
        return 0
    prefix_end = sink_ranges[0][1]
    n_prefix_blks = (prefix_end + block_size - 1) // block_size
    return min(int(seq_len), n_prefix_blks * block_size)


def _resolve_min_k_sel(
    seq_len: int,
    block_size: int,
    keep_ratio: float,
    local_win: int,
    sink_ranges: tuple[tuple[int, int], ...],
) -> int:
    """Return explicit k_sel override (or 0 to use keep_ratio default).

    Guarantees sink conditioning blocks + diagonal + local window are never
    truncated by Top-K when a short sequence has many conditioning blocks.
    """
    if not sink_ranges:
        return 0
    from gaudirt.sparse_attn import _sink_block_flags

    n_kv = (int(seq_len) + block_size - 1) // block_size
    n_sink = sum(_sink_block_flags(int(seq_len), block_size, sink_ranges))
    default_k = max(1, min(n_kv, int(round(n_kv * keep_ratio))))
    min_k = min(n_kv, n_sink + max(1, 2 * max(0, int(local_win)) + 1))
    return min_k if min_k > default_k else 0


def prewarm_sparse_prior(
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    sink_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> None:
    """Pre-populate the shared PooledKVTopK prior bias outside Dynamo tracing.

    Calling this once per request shape eliminates Dynamo graph breaks inside
    all compiled DiT blocks from step 0 onward, runs leading non-video
    conditioning queries (text/keyframe/audio) via exact dense SDPA, and
    preserves all conditioning KV blocks (``sink_ranges``) with ``+1.5e4``
    prior bias for every video query block. When ``sink_ranges`` changes within
    the same ``(seq_len, dense_prefix)``, the pre-allocated device prior buffer
    is updated in-place so compiled blocks keep the exact same tensor identity
    with zero recompiles.
    """
    mode, keep_ratio, block_size, min_seq, local_win = _sparse_config()
    if mode != "pooled_topk" or seq_len < min_seq or device.type != "gaudirt":
        return

    from gaudirt.sparse_attn import PooledKVTopKRouter

    seq_i = int(seq_len)
    norm_sinks = _normalize_sink_ranges(sink_ranges, seq_i)
    dense_prefix = _resolve_dense_prefix_len(seq_i, block_size, norm_sinks)
    k_sel = _resolve_min_k_sel(seq_i, block_size, keep_ratio, local_win, norm_sinks)
    pkey = (seq_i, block_size, local_win, dtype, str(device))
    _SHARED_POOLED_PRIOR_KSEL[pkey] = k_sel
    _SHARED_POOLED_DENSE_PREFIX[pkey] = dense_prefix
    if dense_prefix >= seq_i:
        _SHARED_POOLED_PRIOR_SINKS[pkey] = norm_sinks
        return

    n_prefix_blks = dense_prefix // block_size
    existing = _SHARED_POOLED_PRIORS.get(pkey)
    need_rebuild = (
        existing is None
        or _SHARED_POOLED_PRIOR_SINKS.get(pkey) != norm_sinks
        or int(existing.shape[-2]) != ((seq_i - dense_prefix + block_size - 1) // block_size)
    )
    if not need_rebuild:
        return

    router = PooledKVTopKRouter(
        block_size=block_size,
        keep_ratio=keep_ratio,
        num_selected_blocks=k_sel or None,
        local_window_blocks=local_win,
        sink_ranges=norm_sinks,
    )
    full_prior = router.build_prior_bias(seq_i, seq_i, dtype, torch.device("cpu"))
    vid_prior = (
        full_prior[:, n_prefix_blks:, :].contiguous()
        if n_prefix_blks > 0
        else full_prior
    )
    if existing is not None and tuple(existing.shape) == tuple(vid_prior.shape):
        existing.copy_(vid_prior)
    else:
        _SHARED_POOLED_PRIORS[pkey] = vid_prior.to(device)
    _SHARED_POOLED_PRIOR_SINKS[pkey] = norm_sinks


class GaudiRTSDPABackend(AttentionBackend):
    """Attention backend lowering directly to GaudiRT SDPA / block-sparse SDPA."""

    accept_output_buffer: bool = False

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.TORCH_SDPA

    @staticmethod
    def get_impl_cls() -> type["GaudiRTSDPAImpl"]:
        return GaudiRTSDPAImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        return None


class GaudiRTSDPAImpl(AttentionImpl):
    """Zero-copy, Dynamo-traceable SDPA implementation for GaudiRT.

    Dispatches dense attention through ``F.scaled_dot_product_attention`` (which
    lowers natively to GaudiRT ``sdpa_recomp_fwd`` and honors ``GAUDIRT_SDPA_FP8=1``)
    and optionally routes long non-causal self-attention segments to
    ``gaudirt.sparse_attn`` (``PooledKVTopKRouter`` / ``RadialBlockMask``).
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool = False,
        softmax_scale: float | None = None,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args: Any,
    ) -> None:
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else self.num_heads
        self.head_size = int(head_size)
        self.causal = bool(causal)
        self.softmax_scale = (
            float(softmax_scale)
            if softmax_scale is not None
            else float(head_size) ** -0.5
        )
        self.dropout = float(extra_impl_args.get("dropout_p", 0.0))
        self.prefix = prefix

    @torch._dynamo.disable
    def _build_pooled_prior(
        self,
        pkey: tuple[int, int, int, torch.dtype, str],
        seq_len: int,
        block_size: int,
        keep_ratio: float,
        local_win: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        from gaudirt.sparse_attn import PooledKVTopKRouter

        router = PooledKVTopKRouter(
            block_size=block_size,
            keep_ratio=keep_ratio,
            local_window_blocks=local_win,
        )
        prior = router.build_prior_bias(
            seq_len, seq_len, dtype, torch.device("cpu")
        ).to(device)
        _SHARED_POOLED_PRIORS[pkey] = prior
        _SHARED_POOLED_PRIOR_SINKS[pkey] = ()
        _SHARED_POOLED_PRIOR_KSEL.setdefault(pkey, 0)
        return prior

    def _get_pooled_prior(
        self,
        seq_len: int,
        block_size: int,
        keep_ratio: float,
        local_win: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, int, int]:
        pkey = (seq_len, block_size, local_win, dtype, str(device))
        dense_prefix = _SHARED_POOLED_DENSE_PREFIX.get(pkey, 0)
        if pkey in _SHARED_POOLED_PRIORS:
            return (
                _SHARED_POOLED_PRIORS[pkey],
                _SHARED_POOLED_PRIOR_KSEL.get(pkey, 0),
                dense_prefix,
            )
        prior = self._build_pooled_prior(
            pkey, seq_len, block_size, keep_ratio, local_win, dtype, device
        )
        return prior, _SHARED_POOLED_PRIOR_KSEL.get(pkey, 0), dense_prefix

    def _run_dense_4d(
        self,
        q_bhsd: torch.Tensor,
        k_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = None
        is_causal = self.causal
        if is_causal and q_bhsd.shape[-2] != k_bhsd.shape[-2]:
            is_causal = False
            if q_bhsd.shape[-2] > 1:
                lq = q_bhsd.shape[-2]
                lk = k_bhsd.shape[-2]
                attn_mask = torch.ones(
                    lq, lk, dtype=torch.bool, device=q_bhsd.device
                ).tril(diagonal=lk - lq)
        kwargs: dict[str, Any] = {
            "attn_mask": attn_mask,
            "dropout_p": self.dropout,
            "is_causal": is_causal,
            "scale": self.softmax_scale,
        }
        if q_bhsd.shape[1] != k_bhsd.shape[1]:
            kwargs["enable_gqa"] = True
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, **kwargs)

    def _maybe_run_sparse_4d(
        self,
        q_bhsd: torch.Tensor,
        k_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.causal or self.dropout != 0.0:
            return None
        if q_bhsd.device.type != "gaudirt":
            return None
        if q_bhsd.shape[-2] != k_bhsd.shape[-2]:
            return None
        mode, keep_ratio, block_size, min_seq, local_win = _sparse_config()
        seq_len = int(q_bhsd.shape[-2])
        if not mode or seq_len < min_seq:
            return None
        from gaudirt.sparse_attn import block_sparse_sdpa, pooled_kv_topk

        use_fp8 = _sdpa_fp8_enabled()
        if mode == "pooled_topk":
            pkey = (seq_len, block_size, local_win, q_bhsd.dtype, str(q_bhsd.device))
            if _SHARED_POOLED_DENSE_PREFIX.get(pkey, 0) >= seq_len:
                return None
            prior, k_sel, dense_prefix = self._get_pooled_prior(
                seq_len, block_size, keep_ratio, local_win, q_bhsd.dtype, q_bhsd.device
            )
            if dense_prefix > 0:
                q_prefix = q_bhsd[:, :, :dense_prefix, :]
                q_vid = q_bhsd[:, :, dense_prefix:, :]
                out_prefix = self._run_dense_4d(q_prefix, k_bhsd, v_bhsd)
                indices = pooled_kv_topk(
                    q_vid,
                    k_bhsd,
                    prior_bias=prior,
                    block_size=block_size,
                    k_sel=k_sel,
                    keep_ratio=keep_ratio,
                )
                out_vid = block_sparse_sdpa(
                    q_vid,
                    k_bhsd,
                    v_bhsd,
                    indices,
                    block_size=block_size,
                    scale=self.softmax_scale,
                    use_fp8=use_fp8,
                )
                return torch.cat((out_prefix, out_vid), dim=-2)
            indices = pooled_kv_topk(
                q_bhsd,
                k_bhsd,
                prior_bias=prior,
                block_size=block_size,
                k_sel=k_sel,
                keep_ratio=keep_ratio,
            )
            return block_sparse_sdpa(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                indices,
                block_size=block_size,
                scale=self.softmax_scale,
                use_fp8=use_fp8,
            )
        raise ValueError(
            f"Unsupported GAUDIRT_H3_SPARSE_MODE={mode!r}; expected 'pooled_topk' or empty"
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        del attn_metadata
        # [B, S, H, D] -> [B, H, S, D]
        q_bhsd = query.transpose(1, 2)
        k_bhsd = key.transpose(1, 2)
        v_bhsd = value.transpose(1, 2)
        out = self._maybe_run_sparse_4d(q_bhsd, k_bhsd, v_bhsd)
        if out is None:
            out = self._run_dense_4d(q_bhsd, k_bhsd, v_bhsd)
        return out.transpose(1, 2)

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        del max_seqlen
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(v) for v in cu_seqlens.tolist())
        )
        total = int(query.shape[0])

        # Fast path 1: single full-length packed sequence (zero extra copy/alloc).
        if len(bounds) == 2 and bounds[0] == 0 and bounds[1] == total:
            return self.forward(
                query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), None
            ).squeeze(0)

        # Fast path 2: single active sequence + trailing alignment padding
        # (MiniMax-H3's standard 64-aligned packed layout: (0, used, total)).
        if (
            len(bounds) == 3
            and bounds[0] == 0
            and 0 < bounds[1] < total
            and bounds[2] == total
        ):
            used = bounds[1]
            active = self.forward(
                query[:used].unsqueeze(0),
                key[:used].unsqueeze(0),
                value[:used].unsqueeze(0),
                None,
            ).squeeze(0)
            return torch.cat((active, query[used:] * 0), dim=0)

        # General multi-segment packed varlen (functional cat — Dynamo-traceable).
        pieces: list[torch.Tensor] = []
        cursor = 0
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start > cursor:
                pieces.append(
                    torch.zeros(
                        (start - cursor, *query.shape[1:]),
                        dtype=query.dtype,
                        device=query.device,
                    )
                )
            if stop > start:
                seg = self.forward(
                    query[start:stop].unsqueeze(0),
                    key[start:stop].unsqueeze(0),
                    value[start:stop].unsqueeze(0),
                    None,
                ).squeeze(0)
                pieces.append(seg)
            cursor = max(cursor, stop)
        if cursor < total:
            pieces.append(
                torch.zeros(
                    (total - cursor, *query.shape[1:]),
                    dtype=query.dtype,
                    device=query.device,
                )
            )
        if not pieces:
            return torch.zeros_like(query)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


__all__ = ["GaudiRTSDPABackend", "GaudiRTSDPAImpl", "prewarm_sparse_prior"]
