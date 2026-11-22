"""SGLang multimodal_gen out-of-tree platform plugin for GaudiRT."""

from __future__ import annotations

import os

_compiler_registered = False


def _gaudirt_mmgen_backend(graph_module, example_inputs, **kwargs):
    from gaudirt.compiler import gaudirt_backend

    options = kwargs.get("options") or {}
    row_chunk_size = int(
        options.get(
            "row_chunk_size",
            os.environ.get("GAUDIRT_MMGEN_ROW_CHUNK_SIZE", "4608"),
        )
    )
    bucket_step = int(
        options.get(
            "bucket_step",
            os.environ.get("GAUDIRT_MMGEN_BUCKET_STEP", "256"),
        )
    )
    return gaudirt_backend(
        graph_module,
        example_inputs,
        row_chunk_size=row_chunk_size,
        bucket_step=bucket_step,
    )


def activate() -> str:
    """Entry point for ``sglang.multimodal_gen.platforms``."""
    global _compiler_registered
    import gaudirt  # Registers PrivateUse1 device, c10d backend, and zero-legacy-bridge audit.

    if not _compiler_registered:
        import torch._dynamo
        from gaudirt.compiler import gaudirt_backend

        existing = torch._dynamo.list_backends(exclude_tags=())
        if "gaudirt" not in existing:
            torch._dynamo.register_backend(gaudirt_backend, name="gaudirt")
        if "gaudirt_mmgen" not in existing:
            torch._dynamo.register_backend(_gaudirt_mmgen_backend, name="gaudirt_mmgen")
        _compiler_registered = True

    return "sglang_gaudirt.multimodal_gen.platform.GaudiRTMultimodalPlatform"


__all__ = ["activate"]
