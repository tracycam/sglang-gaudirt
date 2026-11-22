"""Intel Gaudi2 (GaudiRT) out-of-tree platform for sglang.multimodal_gen."""

from __future__ import annotations

import os
import random
from functools import lru_cache
from typing import Any

import gaudirt
import numpy as np
import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_DEFAULT_HBM_BYTES = 88 * 1024**3


def _hbm_budget() -> int:
    value = int(os.environ.get("GAUDIRT_HBM_BYTES", str(_DEFAULT_HBM_BYTES)))
    if value <= 0:
        raise ValueError(f"GAUDIRT_HBM_BYTES must be positive, got {value}")
    return value


def _ensure_device_initialized(device_idx: int) -> None:
    idx = int(device_idx)
    if not gaudirt.is_initialized():
        budget = _hbm_budget()
        gaudirt.configure_default_runtime(hbm_bytes=budget)
        gaudirt.set_device(idx)
        gaudirt.initialize_current_device(hbm_bytes=budget)
    elif gaudirt.current_device() != idx:
        gaudirt.set_device(idx)
    _register_mmgen_collectives()


def _resolve_mmgen_comm_group(group_name: str):
    import sglang.multimodal_gen.runtime.distributed.group_coordinator as gc_mod

    groups = getattr(gc_mod, "_groups", None)
    if isinstance(groups, dict) and group_name in groups:
        entry = groups[group_name]
        coord = entry() if callable(entry) else entry
        if coord is None:
            raise RuntimeError(
                f"GaudiRT FX: multimodal_gen collective group {group_name!r} was destroyed"
            )
        return coord.device_group
    return None


_eager_mm_cache: dict[tuple[bool, tuple[int, ...], tuple[int, ...], torch.dtype], Any] = {}


def _run_eager_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Avoid calling .contiguous() on a transposed 2D weight tensor (b = w.t()):
    # eager strided transpose copy on PrivateUse1 is extremely slow, whereas
    # F.linear(a, b.t()) uses hardware transpose_b in MME with zero copy.
    is_transposed_b = (
        b.ndim == 2
        and not b.is_contiguous()
        and b.t().is_contiguous()
    )
    a_c = a if a.is_contiguous() else a.contiguous()
    if is_transposed_b:
        w = b.t()
        key = (True, tuple(a_c.shape), tuple(w.shape), a_c.dtype)
        fn = _eager_mm_cache.get(key)
        if fn is None:
            from gaudirt.compiler import compile as gaudirt_compile

            def _lin_fn(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.linear(x, weight)

            fn = gaudirt_compile(_lin_fn, dynamic_arg_indices=(), bucket_step=1)
            _eager_mm_cache[key] = fn
        return fn(a_c, w)

    b_c = b if b.is_contiguous() else b.contiguous()
    key = (False, tuple(a_c.shape), tuple(b_c.shape), a_c.dtype)
    fn = _eager_mm_cache.get(key)
    if fn is None:
        from gaudirt.compiler import compile as gaudirt_compile

        def _mm_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.mm(x, y)

        fn = gaudirt_compile(_mm_fn, dynamic_arg_indices=(), bucket_step=1)
        _eager_mm_cache[key] = fn
    return fn(a_c, b_c)


def _register_missing_eager_privateuse1_ops() -> None:
    """Register thin eager PrivateUse1 fallbacks for cold uncompiled ops.

    Compiled hot paths trace directly into GaudiRT FX and bypass these fallbacks.
    """
    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::mm", "PrivateUse1"):
        @torch.library.impl("aten::mm", "PrivateUse1")
        def _gaudirt_mm(self: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
            return _run_eager_mm(self, mat2)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::mm.out", "PrivateUse1"):
        @torch.library.impl("aten::mm.out", "PrivateUse1")
        def _gaudirt_mm_out(
            self: torch.Tensor, mat2: torch.Tensor, *, out: torch.Tensor
        ) -> torch.Tensor:
            res = _run_eager_mm(self, mat2)
            out.copy_(res)
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::addmm", "PrivateUse1"):
        @torch.library.impl("aten::addmm", "PrivateUse1")
        def _gaudirt_addmm(
            self: torch.Tensor,
            mat1: torch.Tensor,
            mat2: torch.Tensor,
            *,
            beta=1,
            alpha=1,
        ) -> torch.Tensor:
            prod = _run_eager_mm(mat1, mat2)
            if alpha != 1:
                prod = prod * alpha
            if beta == 0:
                return prod
            if beta == 1:
                return prod + self
            return prod + self * beta

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::addmm.out", "PrivateUse1"):
        @torch.library.impl("aten::addmm.out", "PrivateUse1")
        def _gaudirt_addmm_out(
            self: torch.Tensor,
            mat1: torch.Tensor,
            mat2: torch.Tensor,
            *,
            beta=1,
            alpha=1,
            out: torch.Tensor,
        ) -> torch.Tensor:
            res = torch.addmm(self, mat1, mat2, beta=beta, alpha=alpha)
            out.copy_(res)
            return out

    for op_name, cpu_fn in (
        ("aten::cos", torch.cos),
        ("aten::sin", torch.sin),
        ("aten::exp", torch.exp),
        ("aten::log", torch.log),
        ("aten::reciprocal", torch.reciprocal),
        ("aten::bitwise_not", torch.bitwise_not),
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1"):
            def _make_unary(fn):
                def _impl(self: torch.Tensor) -> torch.Tensor:
                    return fn(self.cpu()).to(self.device)
                return _impl

            torch.library.impl(op_name, "PrivateUse1")(_make_unary(cpu_fn))
        out_name = f"{op_name}.out"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(out_name, "PrivateUse1"):
            def _make_unary_out(fn):
                def _impl_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
                    out.copy_(fn(self.cpu()).to(out.device))
                    return out
                return _impl_out

            torch.library.impl(out_name, "PrivateUse1")(_make_unary_out(cpu_fn))

    for op_name, cpu_fn in (
        ("aten::isinf", torch.isinf),
        ("aten::isfinite", torch.isfinite),
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1"):
            def _make_pred(fn):
                def _impl(self: torch.Tensor) -> torch.Tensor:
                    return fn(self.cpu()).to(self.device)
                return _impl

            torch.library.impl(op_name, "PrivateUse1")(_make_pred(cpu_fn))

    for op_base, cpu_fn in (("aten::any", torch.any), ("aten::all", torch.all)):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op_base, "PrivateUse1"):
            def _make_reduce_all(fn):
                def _impl(self: torch.Tensor) -> torch.Tensor:
                    return fn(self.cpu()).to(self.device)
                return _impl

            torch.library.impl(op_base, "PrivateUse1")(_make_reduce_all(cpu_fn))
        all_out = f"{op_base}.all_out"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(all_out, "PrivateUse1"):
            def _make_reduce_all_out(fn):
                def _impl_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
                    out.copy_(fn(self.cpu()).to(out.device))
                    return out
                return _impl_out

            torch.library.impl(all_out, "PrivateUse1")(_make_reduce_all_out(cpu_fn))
        dim_op = f"{op_base}.dim"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(dim_op, "PrivateUse1"):
            def _make_reduce_dim(fn):
                def _impl_dim(
                    self: torch.Tensor, dim: int, keepdim: bool = False
                ) -> torch.Tensor:
                    return fn(self.cpu(), dim=dim, keepdim=keepdim).to(self.device)
                return _impl_dim

            torch.library.impl(dim_op, "PrivateUse1")(_make_reduce_dim(cpu_fn))

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::nonzero", "PrivateUse1"):
        @torch.library.impl("aten::nonzero", "PrivateUse1")
        def _gaudirt_nonzero(self: torch.Tensor) -> torch.Tensor:
            return torch.nonzero(self.cpu()).to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::nonzero.out", "PrivateUse1"):
        @torch.library.impl("aten::nonzero.out", "PrivateUse1")
        def _gaudirt_nonzero_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
            res = torch.nonzero(self.cpu())
            out.resize_(res.shape)
            out.copy_(res.to(out.device))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::index_fill_.int_Scalar", "PrivateUse1"):
        @torch.library.impl("aten::index_fill_.int_Scalar", "PrivateUse1")
        def _gaudirt_index_fill_inplace(
            self: torch.Tensor, dim: int, index: torch.Tensor, value
        ) -> torch.Tensor:
            res = self.cpu()
            res.index_fill_(dim, index.cpu(), value)
            self.copy_(res.to(self.device))
            return self

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::index_fill.int_Scalar", "PrivateUse1"):
        @torch.library.impl("aten::index_fill.int_Scalar", "PrivateUse1")
        def _gaudirt_index_fill(
            self: torch.Tensor, dim: int, index: torch.Tensor, value
        ) -> torch.Tensor:
            return self.cpu().index_fill(dim, index.cpu(), value).to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::index_put_", "PrivateUse1"):
        @torch.library.impl("aten::index_put_", "PrivateUse1")
        def _gaudirt_index_put_inplace(
            self: torch.Tensor,
            indices: list[torch.Tensor | None],
            values: torch.Tensor,
            accumulate: bool = False,
        ) -> torch.Tensor:
            res = self.cpu()
            idx_cpu = [i.cpu() if i is not None else None for i in indices]
            res.index_put_(tuple(idx_cpu), values.cpu(), accumulate=accumulate)
            self.copy_(res.to(self.device))
            return self

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::abs.out", "PrivateUse1"):
        @torch.library.impl("aten::abs.out", "PrivateUse1")
        def _gaudirt_abs_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
            out.copy_(torch.abs(self).to(out.dtype))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::clamp.out", "PrivateUse1"):
        @torch.library.impl("aten::clamp.out", "PrivateUse1")
        def _gaudirt_clamp_out(
            self: torch.Tensor, min=None, max=None, *, out: torch.Tensor
        ) -> torch.Tensor:
            out.copy_(torch.clamp(self, min=min, max=max).to(out.dtype))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::sum.IntList_out", "PrivateUse1"):
        @torch.library.impl("aten::sum.IntList_out", "PrivateUse1")
        def _gaudirt_sum_out(
            self: torch.Tensor,
            dim: list[int] | None,
            keepdim: bool = False,
            *,
            dtype: torch.dtype | None = None,
            out: torch.Tensor,
        ) -> torch.Tensor:
            res = torch.sum(self.cpu(), dim=dim, keepdim=keepdim, dtype=dtype)
            out.copy_(res.to(out.device))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::bincount", "PrivateUse1"):
        @torch.library.impl("aten::bincount", "PrivateUse1")
        def _gaudirt_bincount(
            self: torch.Tensor,
            weights: torch.Tensor | None = None,
            minlength: int = 0,
        ) -> torch.Tensor:
            w_cpu = weights.cpu() if weights is not None else None
            return torch.bincount(self.cpu(), weights=w_cpu, minlength=minlength).to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::pow.Scalar", "PrivateUse1"):
        @torch.library.impl("aten::pow.Scalar", "PrivateUse1")
        def _gaudirt_pow_scalar(self, exponent: torch.Tensor) -> torch.Tensor:
            return torch.pow(self, exponent.cpu()).to(exponent.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::pow.Scalar_out", "PrivateUse1"):
        @torch.library.impl("aten::pow.Scalar_out", "PrivateUse1")
        def _gaudirt_pow_scalar_out(
            self, exponent: torch.Tensor, *, out: torch.Tensor
        ) -> torch.Tensor:
            out.copy_(torch.pow(self, exponent.cpu()).to(out.device))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::pow.Tensor_Scalar", "PrivateUse1"):
        @torch.library.impl("aten::pow.Tensor_Scalar", "PrivateUse1")
        def _gaudirt_pow_tensor_scalar(self: torch.Tensor, exponent) -> torch.Tensor:
            return torch.pow(self.cpu(), exponent).to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::pow.Tensor_Scalar_out", "PrivateUse1"):
        @torch.library.impl("aten::pow.Tensor_Scalar_out", "PrivateUse1")
        def _gaudirt_pow_tensor_scalar_out(
            self: torch.Tensor, exponent, *, out: torch.Tensor
        ) -> torch.Tensor:
            out.copy_(torch.pow(self.cpu(), exponent).to(out.device))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::linspace.out", "PrivateUse1"):
        @torch.library.impl("aten::linspace.out", "PrivateUse1")
        def _gaudirt_linspace_out(
            start, end, steps: int, *, out: torch.Tensor
        ) -> torch.Tensor:
            out.copy_(torch.linspace(start, end, steps, dtype=out.dtype).to(out.device))
            return out

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::masked_fill_.Scalar", "PrivateUse1"):
        @torch.library.impl("aten::masked_fill_.Scalar", "PrivateUse1")
        def _gaudirt_masked_fill_inplace(
            self: torch.Tensor, mask: torch.Tensor, value
        ) -> torch.Tensor:
            res = self.cpu().masked_fill(mask.cpu(), value)
            self.copy_(res.to(self.device))
            return self

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::masked_fill.Scalar", "PrivateUse1"):
        @torch.library.impl("aten::masked_fill.Scalar", "PrivateUse1")
        def _gaudirt_masked_fill(
            self: torch.Tensor, mask: torch.Tensor, value
        ) -> torch.Tensor:
            return self.cpu().masked_fill(mask.cpu(), value).to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::cumsum", "PrivateUse1"):
        @torch.library.impl("aten::cumsum", "PrivateUse1")
        def _gaudirt_cumsum(
            self: torch.Tensor, dim: int, *, dtype: torch.dtype | None = None
        ) -> torch.Tensor:
            return torch.cumsum(self.cpu(), dim=dim, dtype=dtype).to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::max.dim", "PrivateUse1"):
        @torch.library.impl("aten::max.dim", "PrivateUse1")
        def _gaudirt_max_dim(
            self: torch.Tensor, dim: int, keepdim: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor]:
            vals, idx = torch.max(self.cpu(), dim=dim, keepdim=keepdim)
            return vals.to(self.device), idx.to(self.device)

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::index_copy_", "PrivateUse1"):
        @torch.library.impl("aten::index_copy_", "PrivateUse1")
        def _gaudirt_index_copy_inplace(
            self: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor
        ) -> torch.Tensor:
            n = int(index.numel())
            if n == 0:
                return self
            idx_cpu = index.cpu().view(-1)
            start = int(idx_cpu[0].item())
            # Zero-copy on-device DMA fast path when index is a contiguous range
            # [start, start+1, ..., start+n-1] (the standard packed sequence layout
            # in MiniMaxH3 _embed and denoise_loop — avoids ~1 GB/step PCIe copies!).
            if n == 1 or (
                int(idx_cpu[-1].item()) == start + n - 1
                and bool(
                    torch.equal(
                        idx_cpu,
                        torch.arange(start, start + n, dtype=idx_cpu.dtype),
                    )
                )
            ):
                self.narrow(dim, start, n).copy_(source)
                return self
            res = self.cpu()
            res.index_copy_(dim, idx_cpu, source.cpu())
            self.copy_(res.to(self.device))
            return self

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::floor_divide", "PrivateUse1"):
        @torch.library.impl("aten::floor_divide", "PrivateUse1")
        def _gaudirt_floor_divide(
            self: torch.Tensor, other: torch.Tensor
        ) -> torch.Tensor:
            other_cpu = other.cpu() if isinstance(other, torch.Tensor) else other
            return torch.floor_divide(self.cpu(), other_cpu).to(self.device)


_collectives_registered = False


def _register_mmgen_collectives() -> None:
    global _collectives_registered
    if _collectives_registered:
        return
    # Ensure diffusion_all_reduce custom op exists on torch.ops.sglang.
    import sglang.multimodal_gen.runtime.distributed.group_coordinator  # noqa: F401

    gaudirt.register_comm_group_resolver(_resolve_mmgen_comm_group)
    sgl_ns = getattr(torch.ops, "sglang", None)
    if sgl_ns is not None and hasattr(sgl_ns, "diffusion_all_reduce"):
        kind = gaudirt._C.CollectiveKind
        gaudirt.register_collective_op(
            sgl_ns.diffusion_all_reduce,
            kind.AllReduce,
            "outplace",
            src_index=0,
            group_index=1,
        )
    _collectives_registered = True


def _register_srt_oot_ops() -> None:
    # Qwen3-VL text encoder inside multimodal_gen uses sglang.srt RMSNorm
    # (MultiPlatformOp). Register GaudiRT OOT forwards if sglang.srt is active.
    try:
        from sglang.srt.layers.activation import GeluAndMul, SiluAndMul
        from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
        from sglang.srt.layers.utils.multi_platform import MultiPlatformOp
        from sglang_gaudirt.ops import (
            gelu_and_mul,
            gemma_rms_norm,
            rms_norm,
            silu_and_mul,
        )

        for cls, fn in (
            (RMSNorm, rms_norm),
            (GemmaRMSNorm, gemma_rms_norm),
            (SiluAndMul, silu_and_mul),
            (GeluAndMul, gelu_and_mul),
        ):
            MultiPlatformOp.register_oot_forward(cls, fn, "gaudirt")
    except Exception as exc:
        logger.debug("Optional SRT MultiPlatformOp registration skipped: %s", exc)


class GaudiRTMultimodalPlatform(Platform):
    """Out-of-tree sglang.multimodal_gen Platform backed by GaudiRT."""

    _enum = PlatformEnum.OOT
    device_name = "gaudirt"
    device_type = "gaudirt"
    dispatch_key = "PrivateUse1"
    simple_compile_backend = "gaudirt_mmgen"

    def __init__(self) -> None:
        self._backend_registered = False
        import torch._dynamo

        # Diffusion backbones (50L DiT, 50L Qwen3-VL, 36L ViT-VAE) compile
        # identical-codeblock layer instances per block; default limit (8)
        # silently falls back layers 8..49 to uncompiled eager!
        if torch._dynamo.config.cache_size_limit < 256:
            torch._dynamo.config.cache_size_limit = 256
        if getattr(torch._dynamo.config, "accumulated_cache_size_limit", 0) < 1024:
            torch._dynamo.config.accumulated_cache_size_limit = 1024
        # Match ViT-VAE RMSNorm weight dtype (BF16) with input dtype on GaudiRT FX.
        os.environ.setdefault("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", "0")
        gaudirt.configure_default_runtime(hbm_bytes=_hbm_budget())
        # PyTorch torch.autocast(device_type="gaudirt", enabled=False) still queries
        # torch.gaudirt.get_amp_supported_dtype() during __init__.
        dev_mod = getattr(torch, "gaudirt", None)
        if dev_mod is not None and not hasattr(dev_mod, "get_amp_supported_dtype"):
            dev_mod.get_amp_supported_dtype = lambda: [torch.bfloat16]
        _register_missing_eager_privateuse1_ops()
        _register_srt_oot_ops()

    def init_backend(self) -> None:
        if self._backend_registered:
            return
        gaudirt.configure_default_runtime(hbm_bytes=_hbm_budget())
        import torch._dynamo
        from gaudirt.compiler import gaudirt_backend
        from . import _gaudirt_mmgen_backend

        existing = torch._dynamo.list_backends(exclude_tags=())
        if "gaudirt" not in existing:
            torch._dynamo.register_backend(gaudirt_backend, name="gaudirt")
        if "gaudirt_mmgen" not in existing:
            torch._dynamo.register_backend(_gaudirt_mmgen_backend, name="gaudirt_mmgen")
        _register_missing_eager_privateuse1_ops()
        _register_mmgen_collectives()
        _register_srt_oot_ops()
        self._backend_registered = True

    def apply_server_args_defaults(self, server_args) -> None:
        if hasattr(server_args, "enable_breakable_cuda_graph"):
            server_args.enable_breakable_cuda_graph = False
        if hasattr(server_args, "enable_cuda_graph"):
            server_args.enable_cuda_graph = False
        if hasattr(server_args, "pin_cpu_memory"):
            server_args.pin_cpu_memory = False
        if hasattr(server_args, "disable_autocast"):
            server_args.disable_autocast = True
        pipe_cfg = getattr(server_args, "pipeline_config", None)
        if pipe_cfg is not None and getattr(pipe_cfg, "generator_device", None) is None:
            try:
                setattr(pipe_cfg, "generator_device", "cpu")
            except Exception:
                pass
        if hasattr(server_args, "dit_cpu_offload") and server_args.dit_cpu_offload is None:
            server_args.dit_cpu_offload = False
        if hasattr(server_args, "text_encoder_cpu_offload") and server_args.text_encoder_cpu_offload is None:
            server_args.text_encoder_cpu_offload = False
        if hasattr(server_args, "vae_cpu_offload") and server_args.vae_cpu_offload is None:
            server_args.vae_cpu_offload = False

    def get_compile_backend(self, mode: str | None = None) -> str:
        del mode
        return "gaudirt_mmgen"

    def get_compile_options(self, module: torch.nn.Module) -> dict[str, object] | None:
        del module
        return None

    def get_dispatch_key_name(self) -> str:
        return "native"

    def get_torch_library_dispatch_key(self) -> str:
        return "PrivateUse1"

    def get_torch_distributed_backend_str(self) -> str:
        return "gaudirt"

    def supports_distributed_device_id(self) -> bool:
        return False

    @classmethod
    @lru_cache(maxsize=1)
    def is_float64_supported(cls) -> bool:
        return False

    def tensor_on_device(self, t: torch.Tensor) -> bool:
        return t.device.type == "gaudirt"

    def get_device(self, local_rank: int) -> torch.device:
        idx = int(local_rank)
        _ensure_device_initialized(idx)
        return torch.device("gaudirt", idx)

    @classmethod
    def get_local_torch_device(cls) -> torch.device:
        if gaudirt.is_initialized():
            return torch.device("gaudirt", gaudirt.current_device())
        local_rank = int(getattr(envs, "LOCAL_RANK", 0) or 0)
        _ensure_device_initialized(local_rank)
        return torch.device("gaudirt", local_rank)

    @classmethod
    def set_device(cls, device: torch.device | int) -> None:
        idx = gaudirt._resolve_device_index(device)
        _ensure_device_initialized(idx)

    @classmethod
    def synchronize(cls) -> None:
        if gaudirt.is_initialized():
            gaudirt.synchronize()

    @classmethod
    def empty_cache(cls) -> None:
        if gaudirt.is_initialized():
            gaudirt.empty_cache()

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        del device_id
        return "Intel Gaudi2 (GaudiRT)"

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return f"gaudirt-{int(device_id)}"

    @classmethod
    @lru_cache(maxsize=4)
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        idx = gaudirt._resolve_device_index(device_id)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            return int(gaudirt.mem_get_info(idx)[1])
        return _hbm_budget()

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        idx = gaudirt._resolve_device_index(device)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            return float(gaudirt.memory_allocated(idx))
        return 0.0

    @classmethod
    def get_available_gpu_memory(
        cls,
        device_id: int | None = None,
        distributed: bool = False,
        empty_cache: bool = True,
        cpu_group: Any = None,
    ) -> float:
        if empty_cache and gaudirt.is_initialized():
            gaudirt.empty_cache()
        idx = gaudirt._resolve_device_index(device_id)
        if gaudirt.is_initialized() and idx == gaudirt.current_device():
            free_bytes = float(gaudirt.mem_get_info(idx)[0])
        else:
            free_bytes = float(_hbm_budget())
        if distributed:
            import torch.distributed as dist

            tensor = torch.tensor(free_bytes, dtype=torch.float32)
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=cpu_group)
            free_bytes = float(tensor.item())
        return free_bytes / float(1 << 30)

    @classmethod
    def get_attn_backend_cls_str(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        del head_size, dtype
        if selected_backend not in (
            None,
            AttentionBackendEnum.TORCH_SDPA,
            AttentionBackendEnum.FA,
        ):
            logger.info(
                "GaudiRT multimodal_gen routing requested backend %s to GaudiRTSDPABackend.",
                selected_backend,
            )
        return "sglang_gaudirt.multimodal_gen.attention.GaudiRTSDPABackend"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "sglang_gaudirt.multimodal_gen.communicator.GaudiRTDeviceCommunicator"

    @classmethod
    def get_all_to_all_communicator_cls(cls) -> str:
        return "sglang_gaudirt.multimodal_gen.communicator.GaudiRTDeviceCommunicator"

    @classmethod
    def enable_dit_layerwise_offload_by_default(cls) -> bool:
        return False

    @classmethod
    def apply_rotary_embedding_qk(
        cls,
        q: torch.Tensor,
        k: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        *,
        is_neox: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if q.device.type != "gaudirt" or q.ndim != 3 or k.ndim != 3:
            return None
        rotary_dim = int(cos_sin_cache.shape[-1])
        head_dim = int(q.shape[-1])
        q_heads = int(q.shape[1])
        k_heads = int(k.shape[1])
        pos_i32 = (
            positions if positions.dtype == torch.int32 else positions.to(torch.int32)
        )
        q2, k2 = torch.ops.gaudirt.rotary_embedding_positions.default(
            q.flatten(1, 2),
            k.flatten(1, 2),
            cos_sin_cache,
            pos_i32,
            head_dim,
            rotary_dim,
            bool(is_neox),
        )
        return q2.unflatten(-1, (q_heads, head_dim)), k2.unflatten(-1, (k_heads, head_dim))

    @classmethod
    def optimize_vae(cls, vae: torch.nn.Module) -> torch.nn.Module:
        """Optimize VAEs for GaudiRT:
        - MiniMaxH3AudioVAE (BigVGAN 1D ConvTranspose + weight_norm): run in FP32 on CPU
          while preserving caller device on output for distributed broadcast parity.
        - ViT-based Video/Image VAEs: compute RoPE on CPU FP32, lower 1x1x1 Conv3d to
          pointwise linear, and compile transformer blocks on GaudiRT.
        """
        if type(vae).__name__ == "MiniMaxH3AudioVAE" or getattr(vae, "decoder_type", None) == "bigvgan":
            if not getattr(vae, "_gaudirt_cpu_audio_wrapped", False):
                vae.to(device="cpu", dtype=torch.float32)
                orig_decode = vae.decode
                orig_to = vae.to

                @torch._dynamo.disable
                def _cpu_audio_decode(latents: torch.Tensor, *args, **kwargs):
                    in_dev = latents.device
                    out = orig_decode(
                        latents.to(device="cpu", dtype=torch.float32), *args, **kwargs
                    )
                    if in_dev.type == "gaudirt":
                        return out.to(device=in_dev, dtype=torch.float32)
                    return out

                def _keep_cpu_to(*args, **kwargs):
                    # Keep BigVGAN weights resident on CPU FP32.
                    return orig_to(device="cpu", dtype=torch.float32)

                vae.decode = _cpu_audio_decode
                vae.to = _keep_cpu_to
                vae._gaudirt_cpu_audio_wrapped = True
            return vae

        decoder = getattr(vae, "decoder", None)
        if decoder is None:
            return vae
        pos_embed = getattr(decoder, "pos_embed", None)
        if pos_embed is not None and not getattr(pos_embed, "_gaudirt_cpu_rope", False):
            orig_pos_forward = pos_embed.forward

            def _cpu_pos_forward(img_ids: torch.Tensor):
                dev = img_ids.device
                if dev.type != "gaudirt":
                    return orig_pos_forward(img_ids)
                orig_inv = pos_embed.inv_freq
                if orig_inv.device.type != "cpu":
                    pos_embed.inv_freq = orig_inv.cpu()
                cos, sin = orig_pos_forward(img_ids.cpu())
                return cos.to(dev), sin.to(dev)

            pos_embed.forward = _cpu_pos_forward
            pos_embed._gaudirt_cpu_rope = True

        post_quant = getattr(vae, "post_quant_conv", None)
        if (
            isinstance(post_quant, torch.nn.Conv3d)
            and tuple(post_quant.kernel_size) == (1, 1, 1)
            and tuple(post_quant.stride) == (1, 1, 1)
            and tuple(post_quant.padding) == (0, 0, 0)
            and not getattr(post_quant, "_gaudirt_linear_wrapped", False)
        ):
            def _pointwise_conv3d_forward(z: torch.Tensor) -> torch.Tensor:
                w = post_quant.weight.view(post_quant.out_channels, post_quant.in_channels)
                b = post_quant.bias
                if z.device.type == "gaudirt":
                    w = w.to(device=z.device, dtype=z.dtype)
                    b = b.to(device=z.device, dtype=z.dtype) if b is not None else None
                    # Flatten to 2D so F.linear dispatches through 2D matmul instead of 5D bmm.out.
                    zm = z.movedim(1, -1)
                    lead_shape = zm.shape[:-1]
                    y2d = torch.nn.functional.linear(zm.reshape(-1, post_quant.in_channels), w, b)
                    return y2d.view(*lead_shape, post_quant.out_channels).movedim(-1, 1).contiguous()
                return torch.nn.functional.conv3d(z, post_quant.weight, post_quant.bias)

            post_quant.forward = _pointwise_conv3d_forward
            post_quant._gaudirt_linear_wrapped = True

        blocks = getattr(decoder, "transformer_blocks", None)
        if isinstance(blocks, torch.nn.ModuleList) and len(blocks) > 0:
            for idx in range(len(blocks)):
                if not getattr(blocks[idx], "_gaudirt_compiled", False):
                    compiled_blk = torch.compile(
                        blocks[idx], backend="gaudirt_mmgen", dynamic=False
                    )
                    compiled_blk._gaudirt_compiled = True
                    blocks[idx] = compiled_blk
            for attr in ("x_embedder", "norm_out", "proj_out"):
                sub = getattr(decoder, attr, None)
                if sub is not None and not getattr(sub, "_gaudirt_compiled", False):
                    compiled_sub = torch.compile(
                        sub, backend="gaudirt_mmgen", dynamic=False
                    )
                    compiled_sub._gaudirt_compiled = True
                    setattr(decoder, attr, compiled_sub)
            decode_base = getattr(vae, "decode_base", None)
            if callable(decode_base) and not getattr(vae, "_gaudirt_decode_base_wrapped", False):
                @torch._dynamo.disable
                def _gaudirt_decode_base(z: torch.Tensor, *args, **kwargs):
                    target_dtype = torch.bfloat16
                    for p in decoder.parameters():
                        if p.is_floating_point():
                            target_dtype = p.dtype
                            break
                    if z.is_floating_point() and z.dtype != target_dtype:
                        z = z.to(dtype=target_dtype)
                    return decode_base(z, *args, **kwargs)

                vae.decode_base = _gaudirt_decode_base
                vae._gaudirt_decode_base_wrapped = True
        return vae


def optimize_qwen3vl_encoder(encoder: torch.nn.Module) -> torch.nn.Module:
    """Make Qwen3-VL / MiniMaxH3Qwen3VLEncoder Dynamo-clean & compiled on GaudiRT.

    Computes tiny MRoPE (cos, sin) lookup via CPU cache outside the FX graph so
    GaudiRT FX does not reject reshaped 2D position_ids row gathers, and compiles
    each Qwen3-VL language decoder layer on the GaudiRT multimodal backend.
    """
    from sglang.srt.layers.rotary_embedding.mrope import (
        apply_interleaved_rope,
        apply_rotary_emb,
    )

    model = getattr(encoder, "model", encoder)
    lm = getattr(model, "language_model", None)
    layers = getattr(lm, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
        return encoder

    @torch._dynamo.disable
    def _lookup_mrope_cos_sin(
        rotary_emb: torch.nn.Module,
        positions: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cpu_cache = getattr(rotary_emb, "_gaudirt_cpu_cos_sin_cache", None)
        if cpu_cache is None:
            cpu_cache = rotary_emb.cos_sin_cache.detach().cpu()
            rotary_emb._gaudirt_cpu_cos_sin_cache = cpu_cache
        pos_cpu = positions.detach().cpu().long()
        cos_sin = cpu_cache[pos_cpu]
        cos, sin = cos_sin.chunk(2, dim=-1)
        if pos_cpu.ndim == 2:
            if getattr(rotary_emb, "mrope_interleaved", False):
                cos = apply_interleaved_rope(cos, rotary_emb.mrope_section)
                sin = apply_interleaved_rope(sin, rotary_emb.mrope_section)
            else:
                cos = torch.cat(
                    [m[i] for i, m in enumerate(cos.split(rotary_emb.mrope_section, dim=-1))],
                    dim=-1,
                )
                sin = torch.cat(
                    [m[i] for i, m in enumerate(sin.split(rotary_emb.mrope_section, dim=-1))],
                    dim=-1,
                )
        return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)

    for idx in range(len(layers)):
        layer = layers[idx]
        attn = getattr(layer, "self_attn", None)
        rotary = getattr(attn, "rotary_emb", None) if attn is not None else None
        if rotary is not None and not getattr(rotary, "_gaudirt_mrope_wrapped", False):
            def _make_forward_native(remb):
                def _forward_native(
                    positions: torch.Tensor,
                    query: torch.Tensor,
                    key: torch.Tensor,
                    fused_set_kv_buffer_arg=None,
                ):
                    cos, sin = _lookup_mrope_cos_sin(
                        remb, positions, query.dtype, query.device
                    )
                    q_shape = query.shape
                    q = query.view(q_shape[0], -1, remb.head_size)
                    q_rot = apply_rotary_emb(
                        q[..., : remb.rotary_dim], cos, sin, remb.is_neox_style
                    )
                    if remb.rotary_dim < remb.head_size:
                        q_out = torch.cat((q_rot, q[..., remb.rotary_dim :]), dim=-1)
                    else:
                        q_out = q_rot
                    k_shape = key.shape
                    k = key.view(k_shape[0], -1, remb.head_size)
                    k_rot = apply_rotary_emb(
                        k[..., : remb.rotary_dim], cos, sin, remb.is_neox_style
                    )
                    if remb.rotary_dim < remb.head_size:
                        k_out = torch.cat((k_rot, k[..., remb.rotary_dim :]), dim=-1)
                    else:
                        k_out = k_rot
                    return q_out.reshape(q_shape), k_out.reshape(k_shape)

                return _forward_native

            rotary.forward_native = _make_forward_native(rotary)
            rotary._gaudirt_mrope_wrapped = True
        if not getattr(layer, "_gaudirt_compiled", False):
            compiled_layer = torch.compile(layer, backend="gaudirt_mmgen")
            compiled_layer._gaudirt_compiled = True
            layers[idx] = compiled_layer
    return encoder


def optimize_minimax_h3_pipeline(
    pipeline: Any,
    *,
    use_fp8: bool = True,
    compile_dit: bool = True,
) -> dict[str, Any]:
    """Optimize an upstream ``MiniMaxH3Pipeline`` in-place for GaudiRT (1-card or TP=N).

    Applies dynamic FP8 linear quantization (preserving TP collectives on
    ``LinearBase``), Qwen3-VL MRoPE + compiled decoder layers, compiled DiT
    blocks with ``GaudiRTSDPABackend``, and GaudiRT VAE optimizations.
    """
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3Attention
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from .fp8 import quantize_multimodal_module_fp8

    dev = current_platform.get_local_torch_device()
    stats: dict[str, Any] = {"device": str(dev)}

    te = pipeline.get_module("text_encoder")
    if te is not None:
        te.to(dtype=torch.bfloat16)
        if use_fp8 and hasattr(te, "model") and hasattr(te.model, "language_model"):
            n_te, saved_te = quantize_multimodal_module_fp8(
                te.model.language_model, device=dev
            )
            stats["text_encoder_fp8_layers"] = n_te
            stats["text_encoder_saved_gib"] = round(saved_te / (1 << 30), 2)
        te.to(dev)
        optimize_qwen3vl_encoder(te)

    dit = pipeline.get_module("transformer")
    if dit is not None:
        attn_cls = current_platform.get_attn_backend(
            None, dit.arch.attention_head_dim, torch.bfloat16
        )
        for mod in dit.modules():
            if isinstance(mod, MiniMaxH3Attention):
                mod._set_attention_backend(attn_cls)
        if use_fp8:
            n_dit, saved_dit = quantize_multimodal_module_fp8(
                dit,
                exclude=(
                    "video_patch_proj",
                    "audio_patch_proj",
                    "condition_proj",
                    "time_embedder",
                    "final_layer",
                ),
                device=dev,
            )
            stats["dit_fp8_layers"] = n_dit
            stats["dit_saved_gib"] = round(saved_dit / (1 << 30), 2)
        dit.to(dev)
        if compile_dit:
            backend = current_platform.get_compile_backend()
            for i in range(len(dit.blocks)):
                if not getattr(dit.blocks[i], "_gaudirt_compiled", False):
                    # Keep shapes static per (seq_len, unique_timesteps) so
                    # M=1 (step 0) -> M=2 (steps 1..N-1) never triggers Dynamo
                    # SymInt promotion across AdaLN's [M, 3*6*H] -> [3*M, 6*H] view.
                    c_blk = torch.compile(dit.blocks[i], backend=backend, dynamic=False)
                    c_blk._gaudirt_compiled = True
                    dit.blocks[i] = c_blk
            for i in range(len(dit.token_refiner.blocks)):
                if not getattr(dit.token_refiner.blocks[i], "_gaudirt_compiled", False):
                    c_ref = torch.compile(
                        dit.token_refiner.blocks[i], backend=backend, dynamic=False
                    )
                    c_ref._gaudirt_compiled = True
                    dit.token_refiner.blocks[i] = c_ref
            if not getattr(dit, "_gaudirt_sparse_prewarm_wrapped", False):
                from .attention import prewarm_sparse_prior

                orig_dit_fwd = dit.forward

                def _prewarm_dit_fwd(*args, **kwargs):
                    psp = kwargs.get("packed_seq_params")
                    if isinstance(psp, dict):
                        used_len = psp.get("max_seqlen_q")
                        if used_len is not None:
                            prewarm_sparse_prior(int(used_len), torch.bfloat16, dev)
                        host_bounds = psp.get("cu_seqlens_q_host")
                        if host_bounds and len(host_bounds) >= 2:
                            prewarm_sparse_prior(int(host_bounds[-1]), torch.bfloat16, dev)
                    return orig_dit_fwd(*args, **kwargs)

                dit.forward = _prewarm_dit_fwd
                dit._gaudirt_sparse_prewarm_wrapped = True

    for vae_name in ("video_vae", "audio_vae"):
        vae = pipeline.get_module(vae_name)
        if vae is not None:
            current_platform.optimize_vae(vae)

    return stats


__all__ = [
    "GaudiRTMultimodalPlatform",
    "optimize_minimax_h3_pipeline",
    "optimize_qwen3vl_encoder",
]
