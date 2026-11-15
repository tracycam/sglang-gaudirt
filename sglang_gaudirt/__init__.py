"""SGLang entry point for the GaudiRT device."""

import importlib.abc
import importlib.machinery
import sys

_compiler_registered = False
_quant_hook_installed = False

_QUANT_PKG = "sglang.srt.layers.quantization"


class _EarlyQuantLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader):
        self._wrapped = wrapped_loader

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        from .moe import register_early_quant

        register_early_quant()


class _EarlyQuantFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _QUANT_PKG:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _EarlyQuantLoader(spec.loader)
        return spec


def _install_early_quant_hook():
    global _quant_hook_installed
    if _quant_hook_installed:
        return
    _quant_hook_installed = True
    quant_mod = sys.modules.get(_QUANT_PKG)
    if quant_mod is not None and hasattr(quant_mod, "QUANTIZATION_METHODS"):
        from .moe import register_early_quant

        register_early_quant()
    else:
        sys.meta_path.insert(0, _EarlyQuantFinder())


def activate():
    global _compiler_registered
    import gaudirt  # Registers the PrivateUse1 device and audits old-bridge isolation.

    if not _compiler_registered:
        import torch._dynamo
        from gaudirt.compiler import gaudirt_backend

        torch._dynamo.register_backend(gaudirt_backend, name="gaudirt")
        _compiler_registered = True
    _install_early_quant_hook()
    return "sglang_gaudirt.platform.GaudiRTSRTPlatform"
