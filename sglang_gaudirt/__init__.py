# SPDX-License-Identifier: Apache-2.0
"""GaudiRT v2.0 out-of-tree hardware platform plugin for upstream SGLang 1.0.0.

All runtime execution, caching allocation, graph capture, and collectives are
provided by `torch-gaudirt` (`torch.gaudi` PrivateUse1 + `ProcessGroupGaudi`)
directly over GaudiRT. This package only wires SGLang's official OOT contracts
(`SRTPlatform`, `AttentionBackend`, `MultiPlatformOp`, `Sampler`, KV pool /
paged allocator, and single-graph decode runner).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_PLUGINS_REGISTERED = False


def _ensure_torch_gaudirt() -> None:
    """Import `torch_gaudirt` so PyTorch registers the `gaudi` PrivateUse1 backend."""
    import torch_gaudirt  # noqa: F401


def activate() -> str | None:
    """Entry point for `sglang.srt.platforms`.

    Returns the qualified class name of `GaudiSRTPlatform` when Gaudi hardware
    (or explicit `SGLANG_GAUDI_FORCE_ACTIVATE=1` for host unit tests) is present.
    """
    force = os.environ.get("SGLANG_GAUDI_FORCE_ACTIVATE", "").lower() in (
        "1",
        "true",
        "yes",
    )
    try:
        _ensure_torch_gaudirt()
        import torch

        if force or (hasattr(torch, "gaudi") and torch.gaudi.is_available()):
            return "sglang_gaudirt.platform.GaudiSRTPlatform"
    except Exception as exc:
        if force:
            raise
        logger.debug("sglang-gaudirt: Gaudi platform inactive (%s)", exc)
    return None


def register_plugins() -> None:
    """Entry point for `sglang.srt.plugins`.

    Idempotently registers CLI choices (`gaudi` attention & sampling backends)
    and wires all Gaudi2 official OOT `BaseFusedOp` / `MultiPlatformOp` /
    attention registry extensions with zero runtime monkey-patches.
    """
    global _PLUGINS_REGISTERED
    if _PLUGINS_REGISTERED:
        return

    from sglang.srt.mem_cache.platform_kv_cache_dtype import register_kv_cache_dtype
    from sglang.srt.server_args import (
        ATTENTION_BACKEND_CHOICES,
        add_attention_backend_choices,
    )
    import torch

    if "gaudi" not in ATTENTION_BACKEND_CHOICES:
        add_attention_backend_choices(["gaudi"])
    register_kv_cache_dtype("mxfp4", storage_dtype=torch.uint8)

    from sglang_gaudirt.ops import register_gaudi_ops
    from sglang_gaudirt.sampler import register_gaudi_sampler

    register_gaudi_sampler()
    register_gaudi_ops()
    _PLUGINS_REGISTERED = True
