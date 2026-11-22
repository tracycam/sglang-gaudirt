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


_SHARED_POOLED_ROUTERS: dict[tuple[int, float, int], Any] = {}
_SHARED_POOLED_PRIORS: dict[tuple[int, int, int, torch.dtype, str], torch.Tensor] = {}


def prewarm_sparse_prior(
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Pre-populate the shared PooledKVTopK prior bias outside Dynamo tracing.

    Calling this once per request shape eliminates Dynamo graph breaks inside
    all 50 compiled DiT blocks from step 0 onward.
    """
    mode, keep_ratio, block_size, min_seq, local_win = _sparse_config()
    if mode != "pooled_topk" or seq_len < min_seq or device.type != "gaudirt":
        return
    from gaudirt.sparse_attn import PooledKVTopKRouter

    rkey = (block_size, keep_ratio, local_win)
    router = _SHARED_POOLED_ROUTERS.get(rkey)
    if router is None:
        router = PooledKVTopKRouter(
            block_size=block_size,
            keep_ratio=keep_ratio,
            local_window_blocks=local_win,
        )
        _SHARED_POOLED_ROUTERS[rkey] = router
    pkey = (int(seq_len), block_size, local_win, dtype, str(device))
    if pkey not in _SHARED_POOLED_PRIORS:
        _SHARED_POOLED_PRIORS[pkey] = router.build_prior_bias(
            int(seq_len), int(seq_len), dtype, torch.device("cpu")
        ).to(device)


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
        router: Any,
        pkey: tuple[int, int, int, torch.dtype, str],
        seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        prior = router.build_prior_bias(
            seq_len, seq_len, dtype, torch.device("cpu")
        ).to(device)
        _SHARED_POOLED_PRIORS[pkey] = prior
        return prior

    def _get_pooled_prior(
        self,
        router: Any,
        seq_len: int,
        block_size: int,
        local_win: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        pkey = (seq_len, block_size, local_win, dtype, str(device))
        if pkey in _SHARED_POOLED_PRIORS:
            return _SHARED_POOLED_PRIORS[pkey]
        return self._build_pooled_prior(router, pkey, seq_len, dtype, device)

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
        from gaudirt.sparse_attn import PooledKVTopKRouter, block_sparse_sdpa

        use_fp8 = _sdpa_fp8_enabled()
        if mode == "pooled_topk":
            rkey = (block_size, keep_ratio, local_win)
            router = _SHARED_POOLED_ROUTERS.get(rkey)
            if router is None:
                router = PooledKVTopKRouter(
                    block_size=block_size,
                    keep_ratio=keep_ratio,
                    local_window_blocks=local_win,
                )
                _SHARED_POOLED_ROUTERS[rkey] = router
            prior = self._get_pooled_prior(
                router, seq_len, block_size, local_win, q_bhsd.dtype, q_bhsd.device
            )
            indices = router.select_blocks(q_bhsd, k_bhsd, prior_bias=prior)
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
