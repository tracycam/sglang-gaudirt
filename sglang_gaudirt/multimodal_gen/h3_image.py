"""MiniMax-H3-Image 2D ViT-VAE and pipeline adapter on top of upstream sglang.multimodal_gen.

Reuses upstream ``MiniMaxH3Qwen3VLEncoder``, ``MiniMaxH3DiTModel`` (with
``final_layer.load_pdd_fused_heads``), and ``minimax_h3_video_vae``'s
``TransformerBlock`` + ``RotaryEmbeddingND`` (2D mode).
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
)
from sglang.multimodal_gen.configs.models.encoders.minimax_h3_qwen3vl import (
    MiniMaxH3Qwen3VLConfig,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3DiTModel,
    _diffusers_h3_checkpoint,
    _rope_cos_sin_cache,
)
from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
    MiniMaxH3Qwen3VLEncoder,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import (
    RotaryEmbeddingND,
    TransformerBlock,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.vit_utils import (
    create_token_ids,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang_gaudirt.multimodal_gen.fp8 import quantize_multimodal_module_fp8

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class _ViTImageDecoderCore(nn.Module):
    """Whole-graph compiled core for 2D ViT-VAE tile decoding.

    Fuses 1x1 post_quant projection, x_embedder, register/cls concat, all 24
    TransformerBlocks, norm_out, proj_out, and 5D-decomposed unpatchify into a
    single SegmentedRunner with zero Python per-block overhead and zero 6D DMA.
    """

    def __init__(self, parent: MiniMaxH3ImageViTDecoder) -> None:
        super().__init__()
        self.post_quant_conv = parent.post_quant_conv
        self.x_embedder = parent.x_embedder
        self.register_tokens = parent.register_tokens
        self.cls_token = parent.cls_token
        self.transformer_blocks = parent.transformer_blocks
        self.norm_out = parent.norm_out
        self.proj_out = parent.proj_out
        self.out_channels = parent.out_channels
        self.patch_size = parent.patch_size

    def forward(
        self,
        tokens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        h: int,
        w: int,
    ) -> torch.Tensor:
        bsz = tokens.shape[0]
        pq_w = self.post_quant_conv.weight.view(
            self.post_quant_conv.out_channels, self.post_quant_conv.in_channels
        )
        tokens = F.linear(tokens, pq_w, self.post_quant_conv.bias)
        hidden = self.x_embedder(tokens)
        reg = self.register_tokens.expand(bsz, -1, -1)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        hidden = torch.cat((hidden, reg, cls_tok), dim=1)
        rotary = (cos.expand(bsz, -1, -1, -1), sin.expand(bsz, -1, -1, -1))
        for blk in self.transformer_blocks:
            hidden = blk(hidden, rotary)
        hidden = hidden[:, : h * w, :]
        hidden = self.norm_out(hidden)
        patches = self.proj_out(hidden)  # [B, h*w, C*p*p]
        p = self.patch_size
        patches = patches.view(bsz, h, w, self.out_channels, p * p)
        patches = patches.permute(0, 3, 1, 2, 4).reshape(
            bsz * self.out_channels, h, w, p, p
        )
        patches = patches.permute(0, 1, 3, 2, 4).reshape(
            bsz, self.out_channels, h * p, w * p
        )
        return patches


class MiniMaxH3ImageViTDecoder(nn.Module):
    """2D ViT decoder for MiniMax-H3-Image reusing upstream sglang TransformerBlock."""

    def __init__(
        self,
        *,
        in_channels: int = 24,
        out_channels: int = 3,
        patch_size: int = 16,
        num_layers: int = 24,
        heads: int = 16,
        dim_head: int = 64,
        num_register_tokens: int = 4,
        rope_theta: float = 100.0,
        rope_dim_ratio: float = 0.5,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        self.num_register_tokens = int(num_register_tokens)
        dim = heads * dim_head
        rope_apply_dim = int(dim_head * rope_dim_ratio)

        self.post_quant_conv = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.pos_embed = RotaryEmbeddingND(
            rope_apply_dim, rope_theta, n_dim=2, use_angle=True
        )
        self.x_embedder = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, dim))
        self.register_buffer("cls_token", torch.zeros(1, 1, dim), persistent=False)
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    heads=heads,
                    dim_head=dim_head,
                    norm_type="rms_norm",
                    norm_affine=True,
                    qk_norm_type="rms_norm",
                    qk_norm_affine=False,
                    ffn_activation_fn="silu",
                    ffn_use_gated=True,
                    bias=True,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=True, eps=eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size * patch_size)
        self._rope_cache: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._compiled_core: Any = None

    def compile_whole_graph(self, backend: str = "gaudirt_mmgen") -> None:
        core = _ViTImageDecoderCore(self).eval()
        self._compiled_core = torch.compile(
            core, backend=backend, dynamic=False, fullgraph=True
        )

    def _get_2d_rope(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, str(device), dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        coords = create_token_ids(
            (h, w), device="cpu", dtype=torch.float32, id_type="length_normalized"
        )
        suffix = torch.zeros((1, self.num_register_tokens + 1, 2), dtype=torch.float32)
        img_ids = torch.cat((coords, suffix), dim=1)  # [1, h*w+reg+1, 2]
        cos, sin = self.pos_embed(img_ids)
        out = (cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))
        self._rope_cache[key] = out
        return out

    def load_diffusers_checkpoint(self, vae_dir: str | Path) -> None:
        sf_files = sorted(glob.glob(str(Path(vae_dir) / "*.safetensors")))
        raw: dict[str, torch.Tensor] = {}
        for sf in sf_files:
            raw.update(load_file(sf, device="cpu"))
        state: dict[str, torch.Tensor] = {}
        qkv_parts: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        for key, tensor in raw.items():
            if key == "post_quant_conv.weight":
                state[key] = tensor.unsqueeze(2) if tensor.ndim == 4 else tensor
                continue
            if key == "post_quant_conv.bias":
                state[key] = tensor
                continue
            if not key.startswith("decoder."):
                continue
            sub = key[len("decoder.") :]
            if sub.startswith("proj_in."):
                state[sub.replace("proj_in.", "x_embedder.", 1)] = tensor
                continue
            m = re.match(r"^transformer_blocks\.(\d+)\.attn\.to_([qkv])\.(weight|bias)$", sub)
            if m:
                qkv_parts.setdefault((m.group(1), m.group(3)), {})[m.group(2)] = tensor
                continue
            m = re.match(r"^transformer_blocks\.(\d+)\.attn\.to_out\.0\.(weight|bias)$", sub)
            if m:
                state[f"transformer_blocks.{m.group(1)}.attn.to_out.{m.group(2)}"] = tensor
                continue
            m = re.match(r"^transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(weight|bias)$", sub)
            if m:
                up, gate = tensor.chunk(2, dim=0)
                state[f"transformer_blocks.{m.group(1)}.ff.w1.{m.group(2)}"] = (
                    torch.cat((gate, up), dim=0).contiguous()
                )
                continue
            m = re.match(r"^transformer_blocks\.(\d+)\.ff\.net\.2\.(weight|bias)$", sub)
            if m:
                state[f"transformer_blocks.{m.group(1)}.ff.w2.{m.group(2)}"] = tensor
                continue
            state[sub] = tensor
        for (idx, kind), parts in qkv_parts.items():
            # Upstream SelfAttention reshapes to_qkv output as [B, L, heads, 3 * dim_head]
            # before chunk(3, dim=-1), so Q/K/V must be interleaved per head.
            q_p = parts["q"].view(self.heads, self.dim_head, *parts["q"].shape[1:])
            k_p = parts["k"].view(self.heads, self.dim_head, *parts["k"].shape[1:])
            v_p = parts["v"].view(self.heads, self.dim_head, *parts["v"].shape[1:])
            state[f"transformer_blocks.{idx}.attn.to_qkv.{kind}"] = (
                torch.cat((q_p, k_p, v_p), dim=1)
                .reshape(3 * self.heads * self.dim_head, *parts["q"].shape[1:])
                .contiguous()
            )
        self.load_state_dict(state, strict=True)

    @torch.no_grad()
    def decode_tiles(self, z_batch: torch.Tensor) -> torch.Tensor:
        """Decode a batch of latent tiles ``[B, C, H, W]`` -> ``[B, 3, H*16, W*16]``."""
        bsz, c, h, w = z_batch.shape
        dev = self.register_tokens.device
        dtype = self.register_tokens.dtype
        cos, sin = self._get_2d_rope(h, w, dev, dtype)
        if self._compiled_core is not None:
            tokens = (
                z_batch.permute(0, 2, 3, 1)
                .reshape(bsz, h * w, c)
                .contiguous()
                .to(device=dev, dtype=dtype)
            )
            return self._compiled_core(tokens, cos, sin, h, w)
        z5 = z_batch.unsqueeze(2).to(device=dev, dtype=dtype)
        z2 = self.post_quant_conv(z5).squeeze(2)  # [B, C, H, W]
        tokens = z2.permute(0, 2, 3, 1).reshape(bsz, h * w, c).contiguous()
        hidden = self.x_embedder(tokens)
        reg = self.register_tokens.expand(bsz, -1, -1)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        hidden = torch.cat((hidden, reg, cls_tok), dim=1)
        rotary = (cos.expand(bsz, -1, -1, -1), sin.expand(bsz, -1, -1, -1))
        for blk in self.transformer_blocks:
            hidden = blk(hidden, rotary)
        hidden = hidden[:, : h * w, :]
        hidden = self.norm_out(hidden)
        patches = self.proj_out(hidden)  # [B, h*w, 3*16*16]
        p = self.patch_size
        patches = patches.view(bsz, h, w, self.out_channels, p * p)
        patches = patches.permute(0, 3, 1, 2, 4).reshape(
            bsz * self.out_channels, h, w, p, p
        )
        return patches.permute(0, 1, 3, 2, 4).reshape(
            bsz, self.out_channels, h * p, w * p
        )


def _split_tiles(size: int, tile_size: int = 256, overlap_min: int = 64, unit: int = 16):
    if size <= tile_size:
        return [0], [size], 0
    step_max = tile_size - overlap_min
    n = int((size - overlap_min + step_max - 1) // step_max)
    n = max(2, n)
    raw_ov = (n * tile_size - size) / float(n - 1)
    ov = int(round(raw_ov / unit) * unit)
    ov = max(overlap_min, min(tile_size - unit, ov))
    stride = tile_size - ov
    starts = [min(i * stride, size - tile_size) for i in range(n)]
    starts[-1] = size - tile_size
    lens = [tile_size] * n
    return starts, lens, ov


def _blend_1d(tiles: list[torch.Tensor], starts: list[int], total_len: int, dim: int) -> torch.Tensor:
    shape = list(tiles[0].shape)
    shape[dim] = total_len
    acc = torch.zeros(shape, dtype=torch.float32)
    w_acc = torch.zeros(shape, dtype=torch.float32)
    for idx, (tile, start) in enumerate(zip(tiles, starts)):
        length = tile.shape[dim]
        w = torch.ones(length, dtype=torch.float32)
        if idx > 0:
            ov = starts[idx - 1] + tiles[idx - 1].shape[dim] - start
            if ov > 0:
                w[:ov] = torch.linspace(0.0, 1.0, ov + 2)[1:-1]
        if idx + 1 < len(tiles):
            ov = start + length - starts[idx + 1]
            if ov > 0:
                w[-ov:] = torch.linspace(1.0, 0.0, ov + 2)[1:-1]
        view_shape = [1] * tile.ndim
        view_shape[dim] = length
        wv = w.view(*view_shape)
        slc = [slice(None)] * tile.ndim
        slc[dim] = slice(start, start + length)
        acc[tuple(slc)] += tile.float() * wv
        w_acc[tuple(slc)] += wv
    return acc / w_acc.clamp(min=1e-6)


class MiniMaxH3ImageRunner:
    """Native upstream-component MiniMax-H3-Image runner for GaudiRT (1-card or TP=N)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: torch.device,
        use_fp8: bool = True,
        vae_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.use_fp8 = bool(use_fp8)
        self.vae_dtype = vae_dtype

        with open(self.model_dir / "pdd_config.json", encoding="utf-8") as f:
            pdd_cfg = json.load(f)
        self.sigmas = [float(s) for s in pdd_cfg["sigmas"]]
        self.num_steps = int(pdd_cfg["num_inference_steps"])

        with open(self.model_dir / "vae_diffusers" / "config.json", encoding="utf-8") as f:
            self.vae_cfg = json.load(f)
        self.latents_mean = torch.tensor(self.vae_cfg["latents_mean"], dtype=torch.float32).view(1, 24, 1, 1)
        self.latents_std = torch.tensor(self.vae_cfg["latents_std"], dtype=torch.float32).view(1, 24, 1, 1)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / "tokenizer"))
        self.text_encoder = self._load_text_encoder()
        self.dit = self._load_dit()
        self.vae = self._load_vae()

    def _load_text_encoder(self) -> MiniMaxH3Qwen3VLEncoder:
        from sglang.multimodal_gen.runtime.loader.utils import skip_init_modules
        from transformers import AutoConfig

        t0 = time.perf_counter()
        te_dir = self.model_dir / "text_encoder"
        hf_cfg = AutoConfig.from_pretrained(str(te_dir))
        te_cfg = MiniMaxH3Qwen3VLConfig()
        te_cfg.update_model_arch(hf_cfg.__dict__)
        te_cfg.post_diffusers_config_update()
        with skip_init_modules():
            enc = MiniMaxH3Qwen3VLEncoder(te_cfg).eval().to(dtype=torch.bfloat16)

        def _iter_weights():
            for sf in sorted(glob.glob(str(te_dir / "*.safetensors"))):
                for k, v in load_file(sf, device="cpu").items():
                    yield k, v

        enc.load_weights(_iter_weights())
        if self.use_fp8:
            n_conv, saved = quantize_multimodal_module_fp8(
                enc.model.language_model, device=self.device
            )
        else:
            n_conv, saved = 0, 0
        enc.to(self.device)
        from .platform import optimize_qwen3vl_encoder

        optimize_qwen3vl_encoder(enc)
        print(
            f"[H3-Image Qwen3-VL] loaded in {time.perf_counter()-t0:.2f}s "
            f"(fp8_layers={n_conv}, saved={saved/(1<<30):.2f} GiB)",
            flush=True,
        )
        return enc

    def _load_dit(self) -> MiniMaxH3DiTModel:
        from sglang.multimodal_gen.runtime.loader.utils import skip_init_modules

        t0 = time.perf_counter()
        tr_dir = self.model_dir / "transformer_diffusers"
        with open(tr_dir / "config.json", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        dit_cfg = MiniMaxH3DiTConfig()
        dit_cfg.update_model_arch(raw_cfg)
        dit_cfg.arch_config.checkpoint_uses_diffusers_layout = True
        with skip_init_modules():
            dit = MiniMaxH3DiTModel(dit_cfg, hf_config=raw_cfg, quant_config=None).eval()

        # Load Diffusers weights (skip pdd_proj_out.* since pdd_fused_heads.safetensors supplies them)
        def _iter_weights():
            for sf in sorted(glob.glob(str(tr_dir / "*.safetensors"))):
                for k, v in load_file(sf, device="cpu").items():
                    if k.startswith("pdd_proj_out."):
                        continue
                    yield k, v

        params = dict(dit.named_parameters(remove_duplicate=False))
        loaded_names: set[str] = set()
        for name, tensor in _diffusers_h3_checkpoint(_iter_weights()):
            param = params.get(name)
            if param is None:
                continue
            wl = getattr(param, "weight_loader", None)
            if wl is not None:
                wl(param, tensor.to(param.dtype))
            else:
                param.data.copy_(tensor.to(param.dtype))
            loaded_names.add(name)

        # Initialize analytical 3D RoPE inv_freq if absent from Diffusers checkpoint
        if "rope.inv_freq" not in loaded_names:
            rope_theta = float(raw_cfg.get("rope_theta", 10000.0))
            freq_dim = int(dit.arch.rope_inv_freq_len)
            inv_freq = 1.0 / (
                rope_theta
                ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32) / float(2 * freq_dim))
            )
            dit.rope.inv_freq.copy_(inv_freq)

        # Load official 6-step PDD fused image output heads (image-only: video_out.{weight,bias})
        pdd_path = self.model_dir / "pdd_fused_heads.safetensors"
        self._pdd_heads = load_file(str(pdd_path), device="cpu")

        # Bind GaudiRTSDPABackend to every attention module before compile
        attn_cls = current_platform.get_attn_backend(
            None, dit.arch.attention_head_dim, torch.bfloat16
        )
        for mod in dit.modules():
            if isinstance(mod, MiniMaxH3Attention):
                mod._set_attention_backend(attn_cls)

        if self.use_fp8:
            n_conv, saved = quantize_multimodal_module_fp8(
                dit,
                exclude=(
                    "video_patch_proj",
                    "audio_patch_proj",
                    "condition_proj",
                    "time_embedder",
                    "final_layer",
                ),
                device=self.device,
            )
        else:
            n_conv, saved = 0, 0
        dit.to(self.device)

        backend = current_platform.get_compile_backend()
        for i in range(len(dit.blocks)):
            dit.blocks[i] = torch.compile(
                dit.blocks[i], backend=backend, dynamic=False
            )
        for i in range(len(dit.token_refiner.blocks)):
            dit.token_refiner.blocks[i] = torch.compile(
                dit.token_refiner.blocks[i], backend=backend, dynamic=False
            )
        print(
            f"[H3-Image DiT] loaded {len(loaded_names)} params in {time.perf_counter()-t0:.2f}s "
            f"(fp8_layers={n_conv}, saved={saved/(1<<30):.2f} GiB)",
            flush=True,
        )
        return dit

    def _load_vae(self) -> MiniMaxH3ImageViTDecoder:
        t0 = time.perf_counter()
        vae = MiniMaxH3ImageViTDecoder(
            in_channels=int(self.vae_cfg.get("latent_channels", 24)),
            out_channels=int(self.vae_cfg.get("out_channels", 3)),
            patch_size=16,
            num_layers=int(self.vae_cfg.get("decoder_num_layers", 24)),
            heads=int(self.vae_cfg.get("decoder_num_attention_heads", 16)),
            dim_head=int(self.vae_cfg.get("decoder_attention_head_dim", 64)),
            num_register_tokens=int(self.vae_cfg.get("decoder_num_register_tokens", 4)),
            rope_theta=float(self.vae_cfg.get("decoder_rope_theta", 100.0)),
            rope_dim_ratio=float(self.vae_cfg.get("decoder_rope_dim_ratio", 0.5)),
            eps=float(self.vae_cfg.get("decoder_norm_eps", 1e-5)),
        ).eval()
        vae.load_diffusers_checkpoint(self.model_dir / "vae_diffusers")
        vae.to(device=self.device, dtype=self.vae_dtype)
        # Keep pos_embed on CPU for FP32 trig table construction, then upload to device
        vae.pos_embed.inv_freq = vae.pos_embed.inv_freq.cpu()
        vae.compile_whole_graph(backend=current_platform.get_compile_backend())
        print(f"[H3-Image VAE] loaded in {time.perf_counter()-t0:.2f}s", flush=True)
        return vae

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        height: int = 2048,
        width: int = 2048,
        seed: int = 42,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        # 1. Text encoding via upstream MiniMaxH3Qwen3VLEncoder
        from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
            minimax_h3_text_only_ids,
        )

        t_te0 = time.perf_counter()
        input_ids = minimax_h3_text_only_ids(self.tokenizer, prompt)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            prompt_embeds = self.text_encoder.encode_ids(input_ids)
        current_platform.synchronize()
        te_s = time.perf_counter() - t_te0
        l_txt = int(prompt_embeds.shape[0])

        # 2. Prepare 2K image latents + position IDs + RoPE cache (zero padding!)
        lh, lw = height // 16, width // 16
        ph, pw = lh // 2, lw // 2
        n_img = ph * pw
        used = l_txt + n_img
        total = used

        gen = torch.Generator(device="cpu").manual_seed(seed)
        latents = (
            torch.randn((1, 24, 1, lh, lw), generator=gen, dtype=torch.float32)
            * float(self.sigmas[0])
        )
        # Patchify [1, 24, 1, lh, lw] -> [n_img, 96] with patch_size=(1, 2, 2)
        lat_p = (
            latents.view(1, 24, 1, ph, 2, pw, 2)
            .permute(0, 2, 3, 5, 1, 4, 6)
            .reshape(n_img, 96)
            .contiguous()
            .to(self.device)
        )

        # Position IDs matching official H3-Image spatial grid (centered, scaled by 32.0)
        pos_ids = torch.zeros((1, total, 3), dtype=torch.float32)
        pos_ids[0, :l_txt, 0] = torch.arange(l_txt, dtype=torch.float32)
        sqrt_area = float(np.sqrt(lh * lw))
        r_h = lh / sqrt_area
        r_w = lw / sqrt_area
        hg = torch.from_numpy(
            np.linspace((1.0 - r_h) / 2.0, (1.0 + r_h) / 2.0, ph, endpoint=False) * 32.0
        ).to(torch.float32)
        wg = torch.from_numpy(
            np.linspace((1.0 - r_w) / 2.0, (1.0 + r_w) / 2.0, pw, endpoint=False) * 32.0
        ).to(torch.float32)
        gy, gx = torch.meshgrid(hg, wg, indexing="ij")
        pos_ids[0, l_txt : l_txt + n_img, 0] = float(l_txt)
        pos_ids[0, l_txt : l_txt + n_img, 1] = gy.reshape(-1)
        pos_ids[0, l_txt : l_txt + n_img, 2] = gx.reshape(-1)
        freqs = self.dit.rope.cpu()(pos_ids)
        self.dit.rope.to(self.device)
        cos_sin = _rope_cos_sin_cache(freqs, dtype=torch.bfloat16).to(self.device)
        positions = torch.arange(total, dtype=torch.long, device=self.device)
        cu_main = torch.tensor([0, used, total], dtype=torch.int32, device=self.device)
        cu_host = (0, used, total) if total > used else (0, used)

        # Refine prompt embeddings once through upstream token_refiner
        txt_proj, _ = self.dit.condition_proj(prompt_embeds.to(torch.bfloat16))
        cu_ref = torch.tensor([0, l_txt], dtype=torch.int32, device=self.device)
        txt_refined = self.dit.token_refiner(
            txt_proj,
            cu_seqlens=cu_ref,
            cu_seqlens_host=(0, l_txt),
            max_seqlen=l_txt,
        )

        # Combined AdaLN indices (int32 to match GaudiRT FX adaln_modulate / gated_residual_add fusion!)
        comb_idx = torch.zeros(total, dtype=torch.int32)
        comb_idx[:l_txt] = 1
        comb_idx = comb_idx.to(self.device)

        # 3. 6-step PDD denoising loop through upstream MiniMaxH3DiTModel blocks + PDD heads
        from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
        from .attention import prewarm_sparse_prior

        prewarm_sparse_prior(
            used, torch.bfloat16, self.device, sink_ranges=((0, l_txt),)
        )

        pdd_w = self._pdd_heads["video_out.weight"].to(device=self.device, dtype=torch.float32)
        pdd_b = self._pdd_heads["video_out.bias"].to(device=self.device, dtype=torch.float32)

        step_times = []
        for step_idx in range(self.num_steps):
            ts0 = time.perf_counter()
            sigma_cur = self.sigmas[step_idx]
            sigma_nxt = self.sigmas[step_idx + 1]
            t_val = torch.tensor([1.0 - sigma_cur], dtype=torch.float32, device=self.device)
            temb = self.dit.time_embedder(t_val)
            temb_act = F.silu(temb).to(torch.bfloat16)

            img_tokens, _ = self.dit.video_patch_proj(lat_p)
            img_tokens = img_tokens.to(torch.bfloat16)
            if total > used:
                pad_tok = torch.zeros(
                    (total - used, img_tokens.shape[-1]),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                x = torch.cat((txt_refined, img_tokens, pad_tok), dim=0)
            else:
                x = torch.cat((txt_refined, img_tokens), dim=0)

            with set_forward_context(step_idx, None):
                for blk in self.dit.blocks:
                    x = blk(
                        x,
                        adaln_input=temb_act,
                        combined_indices=comb_idx,
                        rope_cache=(cos_sin, positions),
                        cu_seqlens=cu_main,
                        cu_seqlens_host=cu_host,
                        max_seqlen=used,
                    )

            img_hidden = x[l_txt : l_txt + n_img]
            shift_f, scale_f = self.dit.final_layer.adaln_proj(temb_act)
            normed = self.dit.final_layer.norm(img_hidden)
            modulated = (normed * (1.0 + scale_f[0:1]) + shift_f[0:1]).to(torch.float32)
            vel = F.linear(modulated, pdd_w[step_idx], pdd_b[step_idx])
            dt = sigma_cur - sigma_nxt
            lat_p = lat_p + dt * vel
            current_platform.synchronize()
            step_times.append(time.perf_counter() - ts0)

        # 4. 2D ViT-VAE tiled decode (tile-parallel across distributed ranks when world > 1,
        # with single-rank D2H + CPU overlap blending on rank 0 to eliminate OpenMP thrashing).
        import torch.distributed as dist

        t_vae0 = time.perf_counter()
        lat_out = lat_p.cpu().float()
        z = (
            lat_out.view(1, 1, ph, pw, 24, 2, 2)
            .permute(0, 4, 1, 2, 5, 3, 6)
            .reshape(1, 24, lh, lw)
        )
        z = z * self.latents_std + self.latents_mean

        y_starts, y_lens, _ = _split_tiles(height, 256, 64, 16)
        x_starts, x_lens, _ = _split_tiles(width, 256, 64, 16)
        tile_tensors = []
        for yp, yl in zip(y_starts, y_lens):
            for xp, xl in zip(x_starts, x_lens):
                tile_tensors.append(
                    z[:, :, yp // 16 : (yp + yl) // 16, xp // 16 : (xp + xl) // 16]
                )
        n_tiles = len(tile_tensors)
        is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        world = dist.get_world_size() if is_dist else 1
        rank = dist.get_rank() if is_dist else 0

        if is_dist:
            per_rank = (n_tiles + world - 1) // world
            padded_tiles = tile_tensors + [tile_tensors[-1]] * (world * per_rank - n_tiles)
            my_tiles = padded_tiles[rank * per_rank : (rank + 1) * per_rank]
            batch_size = min(per_rank, 31)
            local_chunks = []
            for i in range(0, per_rank, batch_size):
                chunk = my_tiles[i : i + batch_size]
                valid = len(chunk)
                if valid < batch_size:
                    chunk = chunk + [chunk[-1]] * (batch_size - valid)
                local_chunks.append(self.vae.decode_tiles(torch.cat(chunk, dim=0))[:valid])
            local_out = (
                local_chunks[0] if len(local_chunks) == 1 else torch.cat(local_chunks, dim=0)
            ).contiguous()
            gathered_dev = torch.empty(
                (world * per_rank, *local_out.shape[1:]),
                dtype=local_out.dtype,
                device=self.device,
            )
            dist.all_gather_into_tensor(gathered_dev, local_out)
            current_platform.synchronize()
            if rank == 0:
                all_cpu = gathered_dev[:n_tiles].cpu().float()
                decoded_tiles = [all_cpu[j : j + 1] for j in range(n_tiles)]
            else:
                decoded_tiles = []
        else:
            batch_size = min(n_tiles, 31)
            dev_batches = []
            for i in range(0, n_tiles, batch_size):
                chunk = tile_tensors[i : i + batch_size]
                valid = len(chunk)
                if valid < batch_size:
                    chunk = chunk + [chunk[-1]] * (batch_size - valid)
                dev_batches.append((self.vae.decode_tiles(torch.cat(chunk, dim=0)), valid))
            current_platform.synchronize()
            decoded_tiles = []
            for out_dev, valid in dev_batches:
                out_b = out_dev[:valid].cpu().float()
                for j in range(valid):
                    decoded_tiles.append(out_b[j : j + 1])

        if rank == 0:
            nx = len(x_starts)
            row_imgs = []
            for r_idx in range(len(y_starts)):
                row_tiles = decoded_tiles[r_idx * nx : (r_idx + 1) * nx]
                row_imgs.append(_blend_1d(row_tiles, x_starts, width, dim=3))
            img_norm = _blend_1d(row_imgs, y_starts, height, dim=2)
            p_mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
            p_std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
            img = (img_norm * p_std + p_mean).clamp(0.0, 1.0)[0]
            img_u8 = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            vae_s = time.perf_counter() - t_vae0
            if output_path is not None:
                Image.fromarray(img_u8).save(str(output_path))
            img_shape = tuple(img_u8.shape)
            img_mean = float(img_u8.mean())
            img_std = float(img_u8.std())
            img_finite = bool(np.isfinite(img_norm.numpy()).all())
        else:
            vae_s = time.perf_counter() - t_vae0
            img_shape = (height, width, 3)
            img_mean = 0.0
            img_std = 0.0
            img_finite = True

        steady = sum(step_times[1:]) / max(1, len(step_times) - 1)
        return {
            "prompt_tokens": l_txt,
            "packed_used": used,
            "packed_total": total,
            "text_encode_s": te_s,
            "step_times_s": step_times,
            "dit_steady_s_per_step": steady,
            "vae_decode_s": vae_s,
            "image_shape": img_shape,
            "image_mean": img_mean,
            "image_std": img_std,
            "finite": img_finite,
            "output_path": str(output_path) if (output_path is not None and rank == 0) else None,
        }


__all__ = ["MiniMaxH3ImageRunner", "MiniMaxH3ImageViTDecoder"]
