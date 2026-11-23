"""GaudiRT MoE routing, grouped GEMM, and OOT FP8 / MXFP4 / Quark quantization configs for SGLang."""

import sys

import gaudirt
import torch
from torch.nn import Parameter

from gaudirt.fp8_codec import reencode_e4m3fn_half

from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod, Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import QuarkW4A4MXFP4
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import QuarkW4A4MXFp4MoE

_EARLY_QUANT_REGISTERED = False
_MOE_QUANT_REGISTERED = False

_ACTIVATION_MODES = {
    "silu": 0,
    "gelu": 1,
    "gelu_pytorch_tanh": 2,
    "gelu_tanh": 2,
}


def _load_linear_method_base():
    from sglang.srt.layers.quantization.base_config import LinearMethodBase

    return LinearMethodBase


def _load_fused_moe_method_base():
    from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase

    return FusedMoEMethodBase


def _run_gaudirt_fused_moe(
    moe_runner_config,
    layer: torch.nn.Module,
    dispatch_output,
    w13_w: torch.Tensor,
    w2_w: torch.Tensor,
    w13_s: torch.Tensor | None,
    w2_s: torch.Tensor | None,
    quant_mode: int,
    w13_col_exp: torch.Tensor | None = None,
    w2_col_exp: torch.Tensor | None = None,
):
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    if getattr(layer, "w13_weight_bias", None) is not None or getattr(layer, "w2_weight_bias", None) is not None:
        raise ValueError("GaudiRT FusedMoE does not support expert weight biases")
    cfg = moe_runner_config
    if not cfg.is_gated:
        raise ValueError("GaudiRT FusedMoE requires gated MLP experts (is_gated=True)")
    if cfg.apply_router_weight_on_input:
        raise ValueError("GaudiRT FusedMoE does not support apply_router_weight_on_input")
    if cfg.gemm1_alpha is not None or cfg.gemm1_clamp_limit is not None:
        raise ValueError("GaudiRT FusedMoE does not support gemm1_alpha or gemm1_clamp_limit")
    clamp_limit = float(cfg.swiglu_limit) if cfg.swiglu_limit is not None else 0.0
    act_mode = _ACTIVATION_MODES.get(cfg.activation)
    if act_mode is None:
        raise ValueError(f"GaudiRT FusedMoE does not support activation={cfg.activation!r}")

    topk_output = dispatch_output.topk_output
    topk_ids = topk_output.topk_ids
    dp_state = getattr(layer, "_gaudirt_dp_moe_state", None)
    if dp_state is not None and dp_state.valid_mask is not None:
        vm = dp_state.valid_mask
        if topk_ids.shape[0] == vm.shape[0]:
            topk_ids = torch.where(vm, topk_ids, -1)
    out = torch.ops.gaudirt._fused_moe_validated(
        dispatch_output.hidden_states,
        w13_w,
        w2_w,
        topk_output.topk_weights,
        topk_ids,
        w13_s,
        w2_s,
        int(quant_mode),
        int(act_mode),
        int(layer.moe_ep_rank),
        int(layer.moe_ep_size),
        clamp_limit,
        w13_col_exp,
        w2_col_exp,
    )
    if (
        not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False)
        and cfg.routed_scaling_factor not in (None, 1.0)
    ):
        out = out * float(cfg.routed_scaling_factor)
    return StandardCombineInput(hidden_states=out)


def _stage_mxfp4_col_exponents(layer: torch.nn.Module, s13_name: str, s2_name: str) -> None:
    """Precompute static per-column E8M0 exponent offsets [E, N] on TPC via gk_mxfp4_col_exp_u8_v1."""
    for s_name, c_name in ((s13_name, "_gaudirt_w13_col_exp"), (s2_name, "_gaudirt_w2_col_exp")):
        s = getattr(layer, s_name)
        col_exp = torch.ops.gaudirt.mxfp4_col_exp(s.detach().contiguous())
        setattr(layer, c_name, gaudirt.mark_static(col_exp))


def _transpose_moe_param_to_kn(layer: torch.nn.Module, name: str) -> None:
    p = getattr(layer, name)
    p_bytes = p.numel() * p.element_size()
    if gaudirt.mem_get_info()[0] < max(p_bytes * 2, 4 * 1024**3):
        gaudirt.empty_cache()
    kn_dev = torch.ops.gaudirt.transpose_3d_kn(p.detach().contiguous())
    if p.is_contiguous():
        with torch.no_grad():
            dst = p.detach().view(kn_dev.shape)
            dst.copy_(kn_dev)
        del kn_dev
        gaudirt.synchronize()
        setattr(layer, name, Parameter(gaudirt.mark_static(dst), requires_grad=False))
    else:
        del p
        setattr(layer, name, None)
        gaudirt.synchronize()
        setattr(layer, name, Parameter(gaudirt.mark_static(kn_dev), requires_grad=False))


def _ensure_unquant_moe_kn_layout(layer: torch.nn.Module) -> None:
    if getattr(layer, "_gaudirt_moe_kn", False):
        return
    for name in ("w13_weight", "w2_weight"):
        w = getattr(layer, name, None)
        if w is not None and w.ndim == 3:
            _transpose_moe_param_to_kn(layer, name)
    layer._gaudirt_moe_kn = True


class GaudiRTFp8MoEMethod(Fp8MoEMethod):
    """Block-FP8 (128x128) MoE method on GaudiRT with canonical [E, K, N] weights."""

    fuse_routed_scaling_factor_in_topk = True

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        del layer
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not self.block_quant or self.quant_config.weight_block_size is None:
            raise ValueError("GaudiRT FP8 MoE requires block quantization")
        if tuple(self.quant_config.weight_block_size) != (128, 128):
            raise ValueError(
                f"GaudiRT FP8 MoE requires 128x128 blocks, got {self.quant_config.weight_block_size}"
            )
        if getattr(self, "use_mxfp8", False):
            raise ValueError("GaudiRT FP8 MoE does not support use_mxfp8")
        if getattr(self, "with_bias", False):
            raise ValueError("GaudiRT FP8 MoE does not support expert biases")
        if getattr(layer, "w13_input_scale", None) is not None or getattr(layer, "w2_input_scale", None) is not None:
            raise ValueError("GaudiRT FP8 MoE does not support static activation input scales")

        for w_name, s_name in (
            ("w13_weight", "w13_weight_scale_inv"),
            ("w2_weight", "w2_weight_scale_inv"),
        ):
            w = getattr(layer, w_name)
            s = getattr(layer, s_name)
            if w.dtype != torch.float8_e4m3fn or w.ndim != 3 or s.dtype != torch.float32 or s.ndim != 3:
                raise ValueError(f"GaudiRT FP8 MoE expected 3D OCP FP8 weight and FP32 scales for {w_name}")
            device = w.device
            raw_w = w.detach().cpu().contiguous()
            raw_s = s.detach().cpu().contiguous()
            enc_w, adj_s, _ = reencode_e4m3fn_half(raw_w, raw_s)
            enc_kn = enc_w.transpose(1, 2).contiguous()
            adj_kn = adj_s.transpose(1, 2).contiguous()
            del raw_w, raw_s, enc_w, adj_s
            if w.is_contiguous() and s.is_contiguous():
                with torch.no_grad():
                    w_dev = w.detach().view(enc_kn.shape)
                    w_dev.copy_(enc_kn)
                    s_dev = s.detach().view(adj_kn.shape)
                    s_dev.copy_(adj_kn)
                del enc_kn, adj_kn
                setattr(layer, w_name, Parameter(gaudirt.mark_static(w_dev), requires_grad=False))
                setattr(layer, s_name, Parameter(gaudirt.mark_static(s_dev), requires_grad=False))
            else:
                del w, s
                setattr(layer, w_name, None)
                setattr(layer, s_name, None)
                setattr(layer, w_name, Parameter(gaudirt.mark_static(enc_kn.to(device)), requires_grad=False))
                setattr(layer, s_name, Parameter(gaudirt.mark_static(adj_kn.to(device)), requires_grad=False))
        layer.w13_input_scale = None
        layer.w2_input_scale = None
        layer._gaudirt_moe_kn = True

    def apply(self, layer: torch.nn.Module, dispatch_output):
        return _run_gaudirt_fused_moe(
            self.moe_runner_config,
            layer,
            dispatch_output,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
            quant_mode=1,
        )


class GaudiRTFp8LinearMethod(Fp8LinearMethod):
    """OOT Block-FP8 (128x128 or 32x32) and channel/tensor FP8 linear method on GaudiRT."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from .fp8 import (
            prepare_block_weight,
            prepare_channel_weight,
            prepare_dense_block32_weight,
        )

        if self.block_quant:
            if tuple(self.weight_block_size) == (32, 32):
                prepare_dense_block32_weight(layer, "weight_scale_inv")
            else:
                prepare_block_weight(layer, "weight_scale_inv")
        else:
            prepare_channel_weight(layer, "weight_scale")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .fp8 import block_fp8_linear, dense_block32_linear, fp8_linear

        if self.block_quant:
            if getattr(layer, "_gaudirt_fp8_g32_bf16", False):
                return dense_block32_linear(x, layer.weight, bias=bias)
            return block_fp8_linear(
                x, layer.weight, self.weight_block_size, layer.weight_scale_inv, bias=bias
            )
        return fp8_linear(x, layer.weight, layer.weight_scale, bias=bias)


class GaudiRTFp8Config(Fp8Config):
    """OOT Fp8Config dispatching LinearBase and FusedMoE layers to GaudiRT FP8/MXFP4 methods."""

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedFusedMoEMethod,
            UnquantizedLinearMethod,
        )
        from sglang.srt.layers.quantization.utils import is_layer_skipped
        from sglang.srt.layers.radix_attention import RadixAttention

        if isinstance(layer, RadixAttention):
            return None
        if isinstance(layer, LinearBase):
            if is_layer_skipped(prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping):
                return UnquantizedLinearMethod()
            return GaudiRTFp8LinearMethod(self)
        if isinstance(layer, FusedMoE):
            if is_layer_skipped(prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping):
                return UnquantizedFusedMoEMethod(
                    layer.use_triton_kernels, layer.use_flashinfer_trtllm_moe
                )
            if getattr(self, "is_fp4_experts", False):
                return GaudiRTMxfp4MoEMethod(
                    prefix=prefix,
                    scale_param_suffix="_scale_inv",
                    weight_dtype=torch.int8,
                    scale_dtype=torch.float8_e8m0fnu,
                )
            return GaudiRTFp8MoEMethod(self)
        return super().get_quant_method(layer, prefix)


class GaudiRTMxfp4LinearMethod(_load_linear_method_base()):
    """Dense MXFP4 (W4A16 E2M1 + E8M0 group-32) linear method on GaudiRT."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.parameter import GroupQuantScaleParameter, PackedvLLMParameter

        del input_size, output_size, params_dtype
        if input_size_per_partition <= 0 or input_size_per_partition % 32 != 0:
            raise ValueError(
                f"GaudiRT MXFP4 linear requires positive K divisible by 32, got {input_size_per_partition}"
            )
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.pop("weight_loader")
        weight = PackedvLLMParameter(
            data=torch.empty(output_size_per_partition, input_size_per_partition // 2, dtype=torch.uint8),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=weight_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(output_size_per_partition, input_size_per_partition // 32, dtype=torch.uint8),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.weight.dtype != torch.uint8 or layer.weight_scale.dtype != torch.uint8:
            raise ValueError("GaudiRT MXFP4 linear expects uint8 weight and weight_scale")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.ops.gaudirt.mxfp4_linear(x, layer.weight, layer.weight_scale, bias)


class GaudiRTMxfp4MoEMethod(_load_fused_moe_method_base()):
    """MXFP4 (W4A16 E2M1 + E8M0 group-32) MoE method on GaudiRT."""

    fuse_routed_scaling_factor_in_topk = True

    def __init__(
        self,
        prefix: str = "",
        scale_param_suffix: str = "_scale",
        weight_dtype: torch.dtype = torch.uint8,
        scale_dtype: torch.dtype = torch.uint8,
    ):
        super().__init__()
        self.prefix = prefix
        self.with_bias = False
        self.scale_param_suffix = scale_param_suffix
        self.w13_scale_name = f"w13_weight{scale_param_suffix}"
        self.w2_scale_name = f"w2_weight{scale_param_suffix}"
        self.weight_dtype = weight_dtype
        self.scale_dtype = scale_dtype

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.utils import set_weight_attrs

        del params_dtype
        if with_bias:
            raise ValueError("GaudiRT MXFP4 MoE does not support expert biases")
        if hidden_size % 32 != 0 or intermediate_size_per_partition % 32 != 0:
            raise ValueError(
                f"GaudiRT MXFP4 MoE requires hidden_size={hidden_size} and "
                f"intermediate_size_per_partition={intermediate_size_per_partition} divisible by 32"
            )
        if not layer.moe_runner_config.is_gated:
            raise ValueError("GaudiRT MXFP4 MoE requires gated experts")

        self.num_experts = num_experts
        self.intermediate_size_per_partition = intermediate_size_per_partition
        self.hidden_size = hidden_size
        self.with_bias = False
        num_local = int(layer.num_local_experts)
        w13_rows = 2 * intermediate_size_per_partition
        w13_weight = Parameter(
            torch.zeros(num_local, w13_rows, hidden_size // 2, dtype=torch.uint8).view(self.weight_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w13_weight_scale = Parameter(
            torch.zeros(num_local, w13_rows, hidden_size // 32, dtype=torch.uint8).view(self.scale_dtype),
            requires_grad=False,
        )
        layer.register_parameter(self.w13_scale_name, w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w13_weight_scale.quant_method = "group"

        w2_weight = Parameter(
            torch.zeros(num_local, hidden_size, intermediate_size_per_partition // 2, dtype=torch.uint8).view(self.weight_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w2_weight_scale = Parameter(
            torch.zeros(num_local, hidden_size, intermediate_size_per_partition // 32, dtype=torch.uint8).view(self.scale_dtype),
            requires_grad=False,
        )
        layer.register_parameter(self.w2_scale_name, w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        w2_weight_scale.quant_method = "group"

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for name in ("w13_weight", "w2_weight", self.w13_scale_name, self.w2_scale_name):
            tensor = getattr(layer, name)
            if tensor.element_size() != 1:
                raise ValueError(f"GaudiRT MXFP4 MoE expected 1-byte {name}, got {tensor.dtype}")
            if tensor.dtype != torch.uint8:
                u8 = tensor.detach().view(torch.uint8)
                setattr(layer, name, Parameter(u8, requires_grad=False))
            _transpose_moe_param_to_kn(layer, name)
        _stage_mxfp4_col_exponents(layer, self.w13_scale_name, self.w2_scale_name)
        layer._gaudirt_moe_kn = True

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        del layer
        self.moe_runner_config = moe_runner_config

    def apply(self, layer: torch.nn.Module, dispatch_output):
        return _run_gaudirt_fused_moe(
            self.moe_runner_config,
            layer,
            dispatch_output,
            layer.w13_weight,
            layer.w2_weight,
            getattr(layer, self.w13_scale_name),
            getattr(layer, self.w2_scale_name),
            quant_mode=2,
            w13_col_exp=getattr(layer, "_gaudirt_w13_col_exp", None),
            w2_col_exp=getattr(layer, "_gaudirt_w2_col_exp", None),
        )


class GaudiRTMxfp4Config(Mxfp4Config):
    """OOT Mxfp4Config enabled for both LinearBase and FusedMoE layers on GaudiRT."""

    def __init__(self, ignored_layers=None, is_checkpoint_mxfp4_serialized=False, packed_modules_mapping=None):
        super().__init__(
            ignored_layers=ignored_layers,
            is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized,
        )
        self.packed_modules_mapping = packed_modules_mapping or {}

    @classmethod
    def from_config(cls, config):
        quant_method = cls.get_from_keys(config, ["quant_method"])
        is_serialized = "mxfp4" in quant_method
        packed_modules_mapping = cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        ignored = cls.get_from_keys_or(config, ["ignored_layers", "modules_to_not_convert"], None)
        if ignored:
            normalized = []
            for layer_name in ignored:
                base = layer_name.removeprefix("model.")
                normalized.append(base)
                normalized.append(f"model.{base}")
            ignored = normalized
        return cls(
            ignored_layers=ignored,
            is_checkpoint_mxfp4_serialized=is_serialized,
            packed_modules_mapping=packed_modules_mapping,
        )

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.quantization.utils import is_layer_skipped

        if not self.is_checkpoint_mxfp4_serialized:
            raise ValueError("GaudiRT MXFP4 requires pre-quantized MXFP4 checkpoints (E2M1 + E8M0 group-32)")

        if isinstance(layer, LinearBase):
            if self.ignored_layers and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            return GaudiRTMxfp4LinearMethod()
        if isinstance(layer, FusedMoE):
            return GaudiRTMxfp4MoEMethod(prefix=prefix)
        return None


class GaudiRTQuarkW4A4MXFP4(QuarkW4A4MXFP4):
    """OOT Quark MXFP4 dense linear scheme subclass for GaudiRT."""

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(self, "dequantization_config", None) is not None or not self.is_checkpoint_mxfp4_serialized:
            raise ValueError("GaudiRT Quark MXFP4 requires pre-quantized MXFP4 weights")
        if layer.weight.dtype != torch.uint8 or layer.weight_scale.dtype != torch.uint8:
            raise ValueError("GaudiRT Quark MXFP4 linear expects uint8 weight and weight_scale")

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None):
        return torch.ops.gaudirt.mxfp4_linear(x, layer.weight, layer.weight_scale, bias)


class GaudiRTQuarkW4A4MXFp4MoE(QuarkW4A4MXFp4MoE):
    """OOT Quark MXFP4 MoE scheme subclass for GaudiRT."""

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(self, "dequantization_config", None) is not None or not self.is_checkpoint_mxfp4_serialized:
            raise ValueError("GaudiRT Quark MXFP4 MoE requires pre-quantized MXFP4 weights")
        if getattr(self, "with_bias", False):
            raise ValueError("GaudiRT Quark MXFP4 MoE does not support expert biases")
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            tensor = getattr(layer, name)
            if tensor.dtype != torch.uint8:
                raise ValueError(f"GaudiRT Quark MXFP4 MoE expected uint8 {name}, got {tensor.dtype}")
            _transpose_moe_param_to_kn(layer, name)
        _stage_mxfp4_col_exponents(layer, "w13_weight_scale", "w2_weight_scale")
        layer._gaudirt_moe_kn = True

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        del layer
        self.moe_runner_config = moe_runner_config

    def apply_weights(self, layer: torch.nn.Module, dispatch_output):
        return _run_gaudirt_fused_moe(
            self.moe_runner_config,
            layer,
            dispatch_output,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            quant_mode=2,
            w13_col_exp=getattr(layer, "_gaudirt_w13_col_exp", None),
            w2_col_exp=getattr(layer, "_gaudirt_w2_col_exp", None),
        )


class GaudiRTQuarkConfig(QuarkConfig):
    """OOT QuarkConfig returning GaudiRT MXFP4 scheme subclasses without mutating upstream classes."""

    def _check_scheme_supported(self, min_capability: int, error: bool = True) -> bool:
        if min_capability <= 0:
            return True
        return super()._check_scheme_supported(min_capability, error=error)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from sglang.srt.layers.radix_attention import RadixAttention

        if isinstance(layer, RadixAttention):
            if getattr(self, "kv_cache_config", None) is not None:
                raise ValueError("GaudiRT Quark does not support quantized KV caches")
            return None
        return super().get_quant_method(layer, prefix)

    def _get_scheme_from_config(self, config):
        weight_config = config.get("weight")
        input_config = config.get("input_tensors")
        if self._is_mx_fp4(weight_config, input_config):
            return GaudiRTQuarkW4A4MXFP4(
                weight_config,
                input_config,
                is_checkpoint_mxfp4_serialized=self.is_prequantized,
                dequantization_config=self.dequantization_config,
            )
        return super()._get_scheme_from_config(config)

    def get_moe_scheme(self, module: torch.nn.Module, layer_name: str):
        layer_quant_config = self._find_matched_config(layer_name, module)
        if layer_quant_config.get("output_tensors") or layer_quant_config.get("bias"):
            raise NotImplementedError("Quark quantized output_tensors/bias are unsupported")
        weight_config = layer_quant_config.get("weight")
        input_config = layer_quant_config.get("input_tensors")
        if self._is_mx_fp4(weight_config, input_config):
            return GaudiRTQuarkW4A4MXFp4MoE(
                weight_config,
                input_config,
                is_checkpoint_mxfp4_serialized=self.is_prequantized,
                dequantization_config=self.dequantization_config,
            )
        return super().get_moe_scheme(module, layer_name)


def _gaudirt_topk_forward(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded: torch.Tensor | None = None,
    expert_location_dispatch_info=None,
    dynamic_expert_bias: torch.Tensor | None = None,
    router_logits_partials: torch.Tensor | None = None,
):
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    del hidden_states
    cfg = self.topk_config
    if getattr(self, "enable_waterfill", False):
        raise ValueError("GaudiRT TopK does not support waterfill balancing")
    if cfg.custom_routing_function is not None:
        raise ValueError("GaudiRT TopK does not support custom_routing_function")
    shared_cfg = getattr(cfg, "shared_experts", None)
    num_fused_shared = (
        shared_cfg.num_fused_shared_experts
        if shared_cfg is not None
        else getattr(cfg, "num_fused_shared_experts", 0)
    )
    if num_fused_shared != 0:
        raise ValueError("GaudiRT TopK requires num_fused_shared_experts == 0")
    if num_token_non_padded is not None:
        raise ValueError("GaudiRT TopK does not support num_token_non_padded")
    if expert_location_dispatch_info is not None:
        raise ValueError("GaudiRT TopK does not support expert_location_dispatch_info")
    if dynamic_expert_bias is not None and dynamic_expert_bias.ndim != 1:
        raise ValueError("GaudiRT TopK does not support 2D dynamic_expert_bias")
    if router_logits_partials is not None:
        raise ValueError("GaudiRT TopK does not support router_logits_partials")
    if cfg.use_grouped_topk and not (
        cfg.num_expert_group in (None, 1) and cfg.topk_group in (None, 1)
    ):
        raise ValueError(
            f"GaudiRT TopK only supports single-group grouped_topk, got groups={cfg.num_expert_group}, topk_group={cfg.topk_group}"
        )

    if cfg.scoring_func == "softmax":
        scoring_mode = 0
    elif cfg.scoring_func == "sigmoid":
        scoring_mode = 1
    elif cfg.scoring_func == "sqrtsoftplus":
        scoring_mode = 2
    else:
        raise ValueError(f"GaudiRT TopK does not support scoring_func={cfg.scoring_func!r}")

    routed_scale = (
        float(cfg.routed_scaling_factor)
        if (cfg.apply_routed_scaling_factor_on_output and cfg.routed_scaling_factor is not None)
        else 1.0
    )

    logits_2d = router_logits if router_logits.ndim == 2 else router_logits.reshape(-1, router_logits.shape[-1])

    cb_f32 = getattr(self, "_gaudirt_cb_f32", None)
    if dynamic_expert_bias is not None:
        cb_f32 = dynamic_expert_bias if dynamic_expert_bias.dtype == torch.float32 else dynamic_expert_bias.to(dtype=torch.float32)
    elif cb_f32 is None and cfg.correction_bias is not None:
        cb = cfg.correction_bias
        cb_f32 = cb if cb.dtype == torch.float32 else cb.to(dtype=torch.float32)

    topk_weights, topk_ids = torch.ops.gaudirt._moe_router_topk_validated(
        logits_2d,
        cb_f32,
        int(cfg.top_k),
        int(scoring_mode),
        bool(cfg.renormalize),
        float(routed_scale),
    )
    return StandardTopKOutput(topk_weights=topk_weights, topk_ids=topk_ids, router_logits=logits_2d)


def _gaudirt_unquant_moe_forward(self, layer: torch.nn.Module, dispatch_output):
    if getattr(self, "with_bias", False):
        raise ValueError("GaudiRT unquantized FusedMoE does not support expert biases")
    if not getattr(layer, "_gaudirt_moe_kn", False):
        _ensure_unquant_moe_kn_layout(layer)
    return _run_gaudirt_fused_moe(
        self.moe_runner_config,
        layer,
        dispatch_output,
        layer.w13_weight,
        layer.w2_weight,
        None,
        None,
        quant_mode=0,
    )


def _gaudirt_fused_gate_sigmoid_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> None:
    w = gate_weight.reshape(1, -1)
    x = hidden_states.to(w.dtype) if hidden_states.dtype != w.dtype else hidden_states
    gate = torch.nn.functional.linear(x, w)
    scaled = (torch.sigmoid(gate.float()) * shared_output.float()).to(final_hidden_states.dtype)
    final_hidden_states.add_(scaled)


class DpMoeValidMaskState:
    """Pre-forward valid-row mask stager for DP MAX_LEN padded MoE batches.

    Masks IDLE and DP-padded rows' router topk_ids to -1 inside the MoE
    BucketProgram so routed experts only execute real active tokens (e.g.
    1 active token instead of W tokens during live-1 on DP+EP).
    """

    def __init__(self) -> None:
        self.valid_mask: torch.Tensor | None = None
        self._world_size: int = 0
        self._device: torch.device | None = None
        self._all_valid: torch.Tensor | None = None
        self._live1_masks: list[torch.Tensor] | None = None

    def stage_for_batch(self, input_ids: torch.Tensor, forward_batch) -> None:
        orig_global = getattr(forward_batch, "original_global_num_tokens_cpu", None)
        dp_mode = getattr(forward_batch, "dp_padding_mode", None)
        if (
            orig_global is None
            or len(orig_global) <= 1
            or dp_mode is None
            or not dp_mode.is_max_len()
            or input_ids is None
            or input_ids.ndim < 1
        ):
            self.valid_mask = None
            return

        w = len(orig_global)
        padded_global = getattr(forward_batch, "global_num_tokens_padded_cpu", None)
        b_local = int(input_ids.shape[0])
        if padded_global is not None and len(padded_global) == w:
            b_local = max(b_local, int(max(padded_global)))
        total = w * b_local
        dev = input_ids.device
        if self._world_size != w or self._device != dev or self._all_valid is None:
            self._world_size = w
            self._device = dev
            max_rows = max(total, w * int(gaudirt.MAX_BUCKET_ROWS))
            self._all_valid = torch.ones((max_rows, 1), dtype=torch.bool, device=dev)
            self._live1_masks = [
                torch.tensor([[i == r] for i in range(w)], dtype=torch.bool, device=dev)
                for r in range(w)
            ]

        if all(int(n) >= b_local for n in orig_global):
            self.valid_mask = self._all_valid[:total]
            return
        if b_local == 1:
            active_ranks = [i for i, n in enumerate(orig_global) if int(n) > 0]
            if len(active_ranks) == 1:
                self.valid_mask = self._live1_masks[active_ranks[0]]
                return

        mask_cpu = torch.zeros((w, b_local), dtype=torch.bool)
        for r, n in enumerate(orig_global):
            k = min(max(int(n), 0), b_local)
            if k > 0:
                mask_cpu[r, :k] = True
        self.valid_mask = mask_cpu.reshape(-1, 1).to(device=dev, non_blocking=True)


def prepare_model_moe_static_bindings(model: torch.nn.Module) -> DpMoeValidMaskState | None:
    """Eagerly stage canonical [E, K, N] MoE weights and static FP32 router biases before FX capture."""
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.moe.topk import TopK

    dp_moe_state = DpMoeValidMaskState()
    has_moe = False
    for module in model.modules():
        if isinstance(module, FusedMoE):
            has_moe = True
            if not getattr(module, "_gaudirt_moe_kn", False):
                _ensure_unquant_moe_kn_layout(module)
            module._gaudirt_dp_moe_state = dp_moe_state
        if isinstance(module, TopK) and module.topk_config.correction_bias is not None:
            cb = module.topk_config.correction_bias
            module._gaudirt_cb_f32 = gaudirt.mark_static(
                cb.detach().to(dtype=torch.float32).contiguous()
            )
    return dp_moe_state if has_moe else None


def register_early_quant():
    """Register MXFP4 key in SGLang's quantization table on OOT platforms before config resolution."""
    global _EARLY_QUANT_REGISTERED
    if _EARLY_QUANT_REGISTERED:
        return

    if not torch.cuda.is_available():
        torch.cuda.synchronize = lambda *args, **kwargs: None
        torch.cuda.empty_cache = lambda *args, **kwargs: None

    import sglang.srt.layers.quantization as quant_pkg

    quant_pkg.BASE_QUANTIZATION_METHODS["mxfp4"] = GaudiRTMxfp4Config
    quant_pkg.QUANTIZATION_METHODS["mxfp4"] = GaudiRTMxfp4Config
    _EARLY_QUANT_REGISTERED = True


_OOT_QUANT_CONFIGS = {
    "fp8": GaudiRTFp8Config,
    "mxfp8": GaudiRTFp8Config,
    "mxfp4": GaudiRTMxfp4Config,
    "quark": GaudiRTQuarkConfig,
    "quark_mxfp4": GaudiRTQuarkConfig,
}


def get_quantization_config(quantization: str):
    register_early_quant()
    return _OOT_QUANT_CONFIGS.get(quantization)


def register_moe_and_quant():
    """Register MultiPlatformOp OOT forwards for TopK/FusedMoE and early leaf MoE hooks."""
    global _MOE_QUANT_REGISTERED
    if _MOE_QUANT_REGISTERED:
        return

    register_early_quant()

    if "sglang.srt.models.qwen2_moe" in sys.modules:
        raise RuntimeError(
            "GaudiRT platform must initialize before importing sglang.srt.models.qwen2_moe"
        )

    import sglang.kernels.ops.elementwise.elementwise as elem_mod
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.moe.topk import TopK
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.layers.utils.multi_platform import MultiPlatformOp

    orig_gate_op = elem_mod.fused_gate_sigmoid_mul_add
    if not getattr(orig_gate_op, "_gaudirt_oot", False):
        def _dispatch_gate_sigmoid_mul_add(hidden_states, gate_weight, shared_output, final_hidden_states):
            if hidden_states.device.type == "gaudirt":
                return _gaudirt_fused_gate_sigmoid_mul_add(
                    hidden_states, gate_weight, shared_output, final_hidden_states
                )
            return orig_gate_op(hidden_states, gate_weight, shared_output, final_hidden_states)

        _dispatch_gate_sigmoid_mul_add._gaudirt_oot = True
        elem_mod.fused_gate_sigmoid_mul_add = _dispatch_gate_sigmoid_mul_add

    orig_dispatcher_init = StandardDispatcher.__init__
    if not getattr(orig_dispatcher_init, "_gaudirt_oot", False):
        def _gaudirt_dispatcher_init(self, moe_runner_config):
            orig_dispatcher_init(self, moe_runner_config)
            self.skip_local_expert_mapping = True

        _gaudirt_dispatcher_init._gaudirt_oot = True
        StandardDispatcher.__init__ = _gaudirt_dispatcher_init

    UnquantizedFusedMoEMethod.fuse_routed_scaling_factor_in_topk = True
    MultiPlatformOp.register_oot_forward(TopK, _gaudirt_topk_forward, "gaudirt")
    MultiPlatformOp.register_oot_forward(UnquantizedFusedMoEMethod, _gaudirt_unquant_moe_forward, "gaudirt")
    _MOE_QUANT_REGISTERED = True
