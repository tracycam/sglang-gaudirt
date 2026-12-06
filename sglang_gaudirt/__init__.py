"""Official SGLang 1.0+ out-of-tree platform and plugin entry points for GaudiRT."""

from __future__ import annotations

import os

_compiler_registered = False
_plugins_registered = False


def _is_gaudirt_selected() -> bool:
    """Return True when GaudiRT is requested or is the active accelerator."""
    explicit = os.environ.get("SGLANG_PLATFORM", "").strip().lower()
    if explicit:
        return explicit == "gaudirt"
    try:
        import gaudirt  # noqa: F401
    except Exception:
        return False
    return True


def activate() -> str | None:
    """Entry point for ``sglang.srt.platforms``: activate GaudiRT and return platform class."""
    global _compiler_registered
    if not _is_gaudirt_selected():
        return None

    import gaudirt  # noqa: F401 - registers PrivateUse1 "gaudirt" and checks legacy-bridge isolation

    if not _compiler_registered:
        import torch._dynamo
        from gaudirt.compiler import gaudirt_backend

        torch._dynamo.register_backend(gaudirt_backend, name="gaudirt")
        _compiler_registered = True

    return "sglang_gaudirt.platform.GaudiRTSRTPlatform"


def register_plugins() -> None:
    """Entry point for ``sglang.srt.plugins``: register CLI choices, quant configs, and HookRegistry hooks."""
    global _plugins_registered
    if _plugins_registered or not _is_gaudirt_selected():
        return

    from sglang.srt.arg_groups.choices import add_attention_backend_choices

    add_attention_backend_choices(["gaudirt"])

    from .moe import register_early_quant
    from .plugins import register_hooks

    register_early_quant()
    register_hooks()
    _plugins_registered = True
