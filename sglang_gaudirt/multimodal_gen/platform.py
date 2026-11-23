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
        gaudirt.configure_default_runtime(hbm_bytes=_hbm_budget())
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
    def prepare_packed_attention_context(
        cls,
        *,
        seq_len: int,
        sink_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Pre-populate block-sparse prior bias with conditioning sink ranges."""
        from .attention import prewarm_sparse_prior

        prewarm_sparse_prior(int(seq_len), dtype, device, sink_ranges=sink_ranges)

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
            sink_cache: dict[str, Any] = {"key": None, "ranges": ()}

            def _pos_ids(info: Any) -> torch.Tensor | None:
                if info is None:
                    return None
                ids = (
                    info.get("position_ids")
                    if isinstance(info, dict)
                    else getattr(info, "position_ids", None)
                )
                return ids if isinstance(ids, torch.Tensor) else None

            def _psp_get(psp_obj: Any, field: str) -> Any:
                if psp_obj is None:
                    return None
                return (
                    psp_obj.get(field)
                    if isinstance(psp_obj, dict)
                    else getattr(psp_obj, field, None)
                )

            def _contiguous_runs(ids_1d: torch.Tensor) -> list[tuple[int, int]]:
                if ids_1d.numel() == 0:
                    return []
                vals = ids_1d.detach().cpu().to(torch.long).view(-1)
                if vals.numel() == 1:
                    v0 = int(vals[0].item())
                    return [(v0, v0 + 1)]
                # Fast path: contiguous increasing sequence (standard T2VA/FL2VA).
                v0 = int(vals[0].item())
                v1 = int(vals[-1].item())
                if v1 - v0 + 1 == int(vals.numel()) and bool(
                    (vals[1:] == vals[:-1] + 1).all().item()
                ):
                    return [(v0, v1 + 1)]
                sorted_vals = torch.unique(vals, sorted=True).tolist()
                runs: list[tuple[int, int]] = []
                run_s = run_e = int(sorted_vals[0])
                for v in sorted_vals[1:]:
                    vi = int(v)
                    if vi == run_e + 1:
                        run_e = vi
                    else:
                        runs.append((run_s, run_e + 1))
                        run_s = run_e = vi
                runs.append((run_s, run_e + 1))
                return runs

            def _resolve_sink_ranges(
                kw: dict[str, Any], seq_limit: int
            ) -> tuple[tuple[int, int], ...]:
                target_img_ids = _pos_ids(kw.get("img_pos_for_infer_output_info"))
                img_ids = target_img_ids if target_img_ids is not None else _pos_ids(kw.get("img_pos_info"))
                audio_ids = _pos_ids(kw.get("audio_pos_info"))
                text_ids = _pos_ids(kw.get("text_pos_info"))
                raw_tlen = kw.get("refined_prompt_embeds_length")
                live_tlen: int | None = None
                if isinstance(raw_tlen, int):
                    live_tlen = raw_tlen
                elif isinstance(raw_tlen, torch.Tensor) and raw_tlen.numel() == 1:
                    live_tlen = int(raw_tlen.item())
                else:
                    rpsp = kw.get("refiner_packed_seq_params")
                    rcu = _psp_get(rpsp, "cu_seqlens_q_host")
                    if rcu is not None and len(rcu) >= 2:
                        live_tlen = int(rcu[1])
                    else:
                        rcu_t = _psp_get(rpsp, "cu_seqlens_q")
                        if isinstance(rcu_t, torch.Tensor) and rcu_t.numel() >= 2:
                            live_tlen = int(rcu_t[1].item())
                ckey = (
                    int(seq_limit),
                    live_tlen,
                    (img_ids.data_ptr(), int(img_ids.numel())) if img_ids is not None else None,
                    (audio_ids.data_ptr(), int(audio_ids.numel())) if audio_ids is not None else None,
                    (text_ids.data_ptr(), int(text_ids.numel())) if text_ids is not None else None,
                )
                if sink_cache["key"] == ckey:
                    return sink_cache["ranges"]
                ranges: list[tuple[int, int]] = []
                if text_ids is not None and text_ids.numel() > 0:
                    t_flat = text_ids.view(-1)
                    if live_tlen is not None and live_tlen < int(t_flat.numel()):
                        t_flat = t_flat[:live_tlen]
                    ranges.extend(_contiguous_runs(t_flat))
                if audio_ids is not None and audio_ids.numel() > 0:
                    ranges.extend(_contiguous_runs(audio_ids))
                if img_ids is not None and img_ids.numel() > 0:
                    i_flat = img_ids.detach().cpu().view(-1)
                    v_start = int(i_flat.min().item())
                    v_end = int(i_flat.max().item()) + 1
                    if v_start > 0:
                        ranges.append((0, v_start))
                    if v_end < seq_limit:
                        ranges.append((v_end, seq_limit))
                result = tuple(ranges)
                sink_cache["key"] = ckey
                sink_cache["ranges"] = result
                return result

            def _prewarm_dit_fwd(*args, **kwargs):
                psp = kwargs.get("packed_seq_params")
                if psp is not None:
                    used_len = _psp_get(psp, "max_seqlen_q")
                    host_bounds = _psp_get(psp, "cu_seqlens_q_host")
                    active_len = (
                        int(used_len)
                        if used_len is not None
                        else (int(host_bounds[1]) if host_bounds and len(host_bounds) >= 2 else None)
                    )
                    sinks = (
                        _resolve_sink_ranges(kwargs, active_len)
                        if active_len is not None
                        else ()
                    )
                    if used_len is not None:
                        prewarm_sparse_prior(
                            int(used_len), torch.bfloat16, dev, sink_ranges=sinks
                        )
                    if host_bounds and len(host_bounds) >= 2:
                        total_len = int(host_bounds[-1])
                        if used_len is None or total_len != int(used_len):
                            prewarm_sparse_prior(
                                total_len, torch.bfloat16, dev, sink_ranges=sinks
                            )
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
