"""Zero-syscall CPU mmap FP8/E8M0 host embedding tables and extra static bindings for GaudiRT.

Uses ``torch.ops.gaudirt.host_gather_fp8_e8m0`` (C++ OpenMP direct mmap LUT gather)
to eliminate Python ``os.pread()`` syscall bottlenecks, and prepares static device
bindings for dual-layout RoPE tables, split BF16 stream projections, and grouped linears.
"""

from __future__ import annotations

import json
import logging
import mmap
import os
import struct
from typing import Optional

import gaudirt
import torch

logger = logging.getLogger(__name__)


def _mmap_safetensor_u8(shard_path: str, tensor_key: str) -> tuple[torch.Tensor, mmap.mmap, int]:
    """Zero-copy read-only mmap view of a 2D uint8/fp8/e8m0 tensor inside a safetensors shard."""
    fd = os.open(shard_path, os.O_RDONLY)
    try:
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hdr_len, 8))
        info = hdr[tensor_key]
        off0, off1 = info["data_offsets"]
        base = 8 + hdr_len
        fsize = os.fstat(fd).st_size
        mm = mmap.mmap(fd, fsize, access=mmap.ACCESS_READ)
        try:
            mm.madvise(mmap.MADV_RANDOM)
        except Exception:
            pass
        tensor = torch.frombuffer(
            mm, dtype=torch.uint8, count=off1 - off0, offset=base + off0
        ).view(info["shape"])
        return tensor, mm, fd
    except Exception:
        os.close(fd)
        raise


class HostMmapFp8Table:
    """Read-only zero-copy mmap backing for a large FP8 E4M3FN + UE8M0 host table."""

    def __init__(
        self,
        weight_u8: torch.Tensor,
        scale_u8: torch.Tensor,
        mmaps: tuple[mmap.mmap, ...] = (),
        fds: tuple[int, ...] = (),
    ):
        self.weight_u8 = weight_u8
        self.scale_u8 = scale_u8
        self.rows = int(weight_u8.shape[0])
        self.dim = int(weight_u8.shape[1])
        self._mmaps = mmaps
        self._fds = fds

    def __del__(self):
        for mm in getattr(self, "_mmaps", ()):
            try:
                mm.close()
            except Exception:
                pass
        for fd in getattr(self, "_fds", ()):
            try:
                os.close(fd)
            except Exception:
                pass

    @classmethod
    def open_for_layer(cls, model_dir: str, layer_id: int) -> "HostMmapFp8Table":
        """Locate and zero-copy mmap weight & scale tensors for ``layer_id`` from safetensors."""
        w_candidates = (
            f"layers.{layer_id}.engram.embed.weight",
            f"model.layers.{layer_id}.engram.embed.weight",
        )
        s_candidates = (
            f"layers.{layer_id}.engram.embed.scale",
            f"model.layers.{layer_id}.engram.embed.scale",
            f"layers.{layer_id}.engram.embed.weight_scale_inv",
            f"model.layers.{layer_id}.engram.embed.weight_scale_inv",
        )

        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f).get("weight_map", {})
            w_key = next((k for k in w_candidates if k in wmap), None)
            s_key = next((k for k in s_candidates if k in wmap), None)
            if w_key is None or s_key is None:
                raise FileNotFoundError(
                    f"GaudiRT HostMmapFp8Table: missing layer {layer_id} keys in {idx_path}"
                )
            w_path = os.path.join(model_dir, wmap[w_key])
            s_path = os.path.join(model_dir, wmap[s_key])
        else:
            single = os.path.join(model_dir, "model.safetensors")
            if not os.path.isfile(single):
                raise FileNotFoundError(
                    f"GaudiRT HostMmapFp8Table: no safetensors found in {model_dir}"
                )
            fd = os.open(single, os.O_RDONLY)
            try:
                hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                hdr = json.loads(os.pread(fd, hdr_len, 8))
            finally:
                os.close(fd)
            w_key = next((k for k in w_candidates if k in hdr), None)
            s_key = next((k for k in s_candidates if k in hdr), None)
            if w_key is None or s_key is None:
                raise FileNotFoundError(
                    f"GaudiRT HostMmapFp8Table: missing layer {layer_id} keys in {single}"
                )
            w_path = s_path = single

        if w_path == s_path:
            # Share a single mmap/fd when weight and scale live in the same shard.
            fd = os.open(w_path, os.O_RDONLY)
            try:
                hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                hdr = json.loads(os.pread(fd, hdr_len, 8))
                base = 8 + hdr_len
                fsize = os.fstat(fd).st_size
                mm = mmap.mmap(fd, fsize, access=mmap.ACCESS_READ)
                try:
                    mm.madvise(mmap.MADV_RANDOM)
                except Exception:
                    pass
                wi, si = hdr[w_key], hdr[s_key]
                w_off0, w_off1 = wi["data_offsets"]
                s_off0, s_off1 = si["data_offsets"]
                w_t = torch.frombuffer(
                    mm, dtype=torch.uint8, count=w_off1 - w_off0, offset=base + w_off0
                ).view(wi["shape"])
                s_t = torch.frombuffer(
                    mm, dtype=torch.uint8, count=s_off1 - s_off0, offset=base + s_off0
                ).view(si["shape"])
            except Exception:
                os.close(fd)
                raise
            return cls(w_t, s_t, mmaps=(mm,), fds=(fd,))

        w_t, mm1, fd1 = _mmap_safetensor_u8(w_path, w_key)
        try:
            s_t, mm2, fd2 = _mmap_safetensor_u8(s_path, s_key)
        except Exception:
            mm1.close()
            os.close(fd1)
            raise
        return cls(w_t, s_t, mmaps=(mm1, mm2), fds=(fd1, fd2))

    def gather(self, indices_cpu: torch.Tensor) -> torch.Tensor:
        """Zero-syscall C++ OpenMP FP8+E8M0 gather -> BF16 [*indices_cpu.shape, dim]."""
        flat = indices_cpu.reshape(-1).contiguous()
        if flat.dtype != torch.int64:
            flat = flat.to(torch.int64)
        out = torch.ops.gaudirt.host_gather_fp8_e8m0(self.weight_u8, self.scale_u8, flat)
        return out.view(*indices_cpu.shape, self.dim)


def _compute_cpu_hash_ids(hasher, input_ids_cpu: torch.Tensor, forward_batch) -> torch.Tensor:
    """Run EngramHasher on CPU and commit history, matching upstream EngramHasher.forward."""
    from sglang.kernels.ops.embeddings.engram_hash import (
        MODE_DECODE,
        MODE_EXTEND,
        MODE_VERIFY,
    )

    n = int(hasher.max_ngram_size)
    num_tokens = int(input_ids_cpu.shape[0])
    mode = forward_batch.forward_mode
    n_layers = int(hasher.primes.shape[0])
    n_cols = int(hasher.offsets.shape[1])

    orig_mode = getattr(forward_batch, "_original_forward_mode", None)
    is_idle = mode.is_idle() or (orig_mode is not None and orig_mode.is_idle())
    if num_tokens == 0 or is_idle:
        return torch.zeros((num_tokens, n_layers, n_cols), dtype=torch.int64)

    # Ensure hasher history lives on CPU for zero-sync host lookup.
    if hasher.history.device.type != "cpu":
        hasher.history = hasher.history.detach().cpu()

    req_slots = forward_batch.req_pool_indices.detach().to("cpu", dtype=torch.int64)
    positions = forward_batch.positions.detach().to("cpu", dtype=torch.int64)
    bs = int(req_slots.shape[0])

    num_real, block, row, starts = num_tokens, 1, None, None
    history, hist_via_slots = hasher.history, True

    if mode.is_decode():
        kmode = MODE_DECODE
        out_loc = getattr(forward_batch, "out_cache_loc", None)
        if out_loc is not None:
            out_loc_cpu = out_loc[:bs].detach().to("cpu")
            req_slots = torch.where(out_loc_cpu == 0, int(hasher.pad_row), req_slots)
        # Handle DP MAX_LEN padding where num_tokens > bs.
        if bs < num_tokens:
            pad_slots = torch.full((num_tokens - bs,), int(hasher.pad_row), dtype=torch.int64)
            req_slots = torch.cat([req_slots, pad_slots], dim=0)
            num_real = bs
        commit_rows, commit_last = req_slots, None
    elif mode.is_target_verify():
        layout = getattr(forward_batch, "ragged_verify_layout", None)
        if layout is None:
            block = int(forward_batch.spec_info.draft_token_num)
            kmode = MODE_VERIFY
        else:
            starts = layout.qo_indptr_device[:-1].detach().to("cpu", dtype=torch.int64)
            kmode = MODE_EXTEND
        commit_rows = commit_last = None
    else:
        lens_cpu = forward_batch.extend_seq_lens_cpu
        if lens_cpu is not None:
            lens = torch.tensor(lens_cpu, dtype=torch.int64)
        else:
            lens = forward_batch.extend_seq_lens.detach().to("cpu", dtype=torch.int64)
        n_req = min(bs, int(lens.shape[0]))
        req_slots = req_slots[:n_req]
        lens = lens[:n_req]
        if getattr(forward_batch, "extend_start_loc", None) is not None:
            starts = forward_batch.extend_start_loc[:n_req].detach().to("cpu", dtype=torch.int64)
        else:
            starts = torch.cumsum(lens, dim=0) - lens
        row = torch.repeat_interleave(torch.arange(n_req, dtype=torch.int64), lens)
        num_real = int(row.shape[0])
        kmode = MODE_EXTEND
        is_relabelled_decode = orig_mode is not None and orig_mode.is_decode()
        fb_hist = None if is_relabelled_decode else getattr(forward_batch, "engram_history", None)
        if fb_hist is not None and int(fb_hist.shape[0]) == n_req:
            history = fb_hist.detach().to("cpu")
            hist_via_slots = False
        commit_rows = torch.where(lens > 0, req_slots, int(hasher.pad_row))
        commit_last = (starts + lens - 1).clamp(0, max(0, num_tokens - 1))

    hist_rows = history[req_slots] if hist_via_slots else history
    hash_ids, tokens = hasher._torch_hash_ids(
        input_ids_cpu,
        positions,
        kmode,
        hist_rows,
        num_real,
        block,
        row,
        starts,
    )

    if commit_rows is not None and num_tokens > 0:
        last_tokens = tokens if commit_last is None else tokens[commit_last]
        out_loc = forward_batch.out_cache_loc
        if out_loc is not None:
            out_loc_cpu = out_loc.detach().to("cpu")
            if commit_last is not None:
                out_loc_cpu = out_loc_cpu[commit_last]
            elif out_loc_cpu.shape[0] < commit_rows.shape[0]:
                pad_z = torch.zeros(commit_rows.shape[0] - out_loc_cpu.shape[0], dtype=out_loc_cpu.dtype)
                out_loc_cpu = torch.cat([out_loc_cpu, pad_z], dim=0)
            commit_rows = torch.where(out_loc_cpu == 0, int(hasher.pad_row), commit_rows)
        hasher.history[commit_rows] = last_tokens[:, : n - 1].flip(-1).to(hasher.history.dtype)

    return hash_ids


class HostTableStager:
    """Pre-forward host-table gatherer & device stager attached to a compiled model."""

    def __init__(self, hasher, tables: list[HostMmapFp8Table], device: torch.device):
        self.hasher = hasher
        self.tables = tables
        self.device = device
        self._last_staged: tuple[torch.Tensor, ...] = ()

    def stage_for_batch(self, input_ids: torch.Tensor, forward_batch) -> None:
        if forward_batch is None or input_ids is None:
            self._last_staged = ()
            return
        num_tokens = int(input_ids.shape[0])
        mode = forward_batch.forward_mode
        n_cols = int(self.hasher.offsets.shape[1])

        if num_tokens == 0 or mode.is_idle():
            t = max(0, num_tokens)
            staged = tuple(
                torch.zeros((t, n_cols, tbl.dim), dtype=torch.bfloat16, device=self.device)
                for tbl in self.tables
            )
            forward_batch.engram_staged_rows = staged
            self._last_staged = staged
            return

        input_ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        hash_ids_cpu = _compute_cpu_hash_ids(self.hasher, input_ids_cpu, forward_batch)
        staged = tuple(
            tbl.gather(hash_ids_cpu[:, idx]).to(device=self.device, non_blocking=True)
            for idx, tbl in enumerate(self.tables)
        )
        forward_batch.engram_staged_rows = staged
        self._last_staged = staged

    def mark_capture_inputs(self) -> None:
        for tensor in self._last_staged:
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
                torch._dynamo.mark_dynamic(tensor, 0)


def _build_dual_rope_tables(
    freqs_cis: torch.Tensor,
    rope_dim: int,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (rope_table, rope_pairs) FP32 [L, 128] static tables from complex freqs_cis."""
    length = min(int(freqs_cis.shape[0]), int(max_len))
    fc = freqs_cis[:length].detach().cpu()
    cos = fc.real.to(torch.float32)  # [L, rope_dim // 2]
    sin = fc.imag.to(torch.float32)
    half = int(rope_dim) // 2

    # 1. rope_table for gk_rope_tail_bf16_v1: right-aligned inside [0..63] cos, [64..127] sin.
    table = torch.zeros((length, 128), dtype=torch.float32)
    skip = 64 - half
    table[:, :skip] = 1.0
    table[:, skip:64] = cos
    table[:, 64 + skip : 128] = sin
    rope_table = gaudirt.mark_static(table.to(device=device).contiguous())

    # 2. rope_pairs for gk_rope_last64_bf16_v1: duplicated adjacent pairs [c0,c0,... | s0,s0,...].
    pairs = torch.cat(
        [cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1)],
        dim=-1,
    ).contiguous()
    rope_pairs = gaudirt.mark_static(pairs.to(device=device).contiguous())
    return rope_table, rope_pairs


def prepare_model_extra_static_bindings(model: torch.nn.Module) -> Optional[HostTableStager]:
    """Prepare static device bindings for stream-mix, dual RoPE, grouped linears, and host tables."""
    rope_cache: dict[tuple[float, bool], tuple[torch.Tensor, torch.Tensor]] = {}
    stager_tables: list[tuple[int, HostMmapFp8Table]] = []
    hasher = None
    target_device: Optional[torch.device] = None

    for p in model.parameters():
        if p.device.type == "gaudirt":
            target_device = p.device
            break
    if target_device is None:
        return None

    # Determine a sane RoPE table cap (65536 positions = 32 MiB/table, covers all practical ctx).
    max_rope_len = 65536

    for module in model.modules():
        # 1. Host-backed FP8/E8M0 tables + gated residual product
        if hasattr(module, "embed") and hasattr(module, "q_weight") and hasattr(module, "k_weight"):
            gp = (
                module.q_weight.detach().float() * module.k_weight.detach().float()
            ).contiguous().to(device=target_device)
            gp = gaudirt.mark_static(gp)
            module._gaudirt_gate_product = gp
            module.q_weight._gaudirt_gate_product = gp
            tbl = getattr(module.embed, "_gaudirt_mmap_table", None)
            if tbl is not None:
                stager_tables.append((int(module.layer_hash_index), tbl))

        if hasattr(module, "max_ngram_size") and hasattr(module, "hash_windows") and hasattr(module, "primes"):
            hasher = module

        # 2. Stream-mix BF16 hi/lo weight split for fast BF16 MME sinkhorn_stream_stats
        for fn_attr, pair_attr in (
            ("hc_attn_fn", "_gaudirt_hc_attn_fn_pair"),
            ("hc_ffn_fn", "_gaudirt_hc_ffn_fn_pair"),
        ):
            fn_param = getattr(module, fn_attr, None)
            if isinstance(fn_param, torch.Tensor) and fn_param.ndim == 2 and fn_param.shape[0] == 24:
                f32 = fn_param.detach().to(dtype=torch.float32)
                hi = f32.to(dtype=torch.bfloat16)
                lo = (f32 - hi.float()).to(dtype=torch.bfloat16)
                pair = torch.cat([hi, lo], dim=0).contiguous()
                setattr(module, pair_attr, gaudirt.mark_static(pair))
                # Also attach onto the fn tensor itself so _mix_stats_impl finds it via hc.fn.
                fn_param._gaudirt_bf16_pair = getattr(module, pair_attr)

        # 3. Compressed/window attention static bindings (dual RoPE, local sink, grouped wo_a)
        if hasattr(module, "freqs_cis") and hasattr(module, "attn_sink") and hasattr(module, "wo_a"):
            rope_key = (float(getattr(module, "rope_base", 10000.0)), bool(getattr(module, "compress_ratio", 0)))
            if rope_key not in rope_cache:
                rope_cache[rope_key] = _build_dual_rope_tables(
                    module.freqs_cis,
                    int(getattr(module, "qk_rope_head_dim", 64)),
                    max_rope_len,
                    target_device,
                )
            module._gaudirt_rope_table, module._gaudirt_rope_pairs = rope_cache[rope_key]

            rank = int(getattr(module, "attn_tp_rank", 0))
            n_local = int(getattr(module, "n_local_heads", module.attn_sink.shape[0]))
            sink_slice = (
                module.attn_sink.detach()[rank * n_local : (rank + 1) * n_local]
                .to(dtype=torch.float32, device=target_device)
                .contiguous()
            )
            module._gaudirt_attn_sink_local = gaudirt.mark_static(sink_slice)

            n_groups = int(getattr(module, "n_local_groups", 1))
            o_rank = int(getattr(module, "o_lora_rank", 1))
            wo_a_w = module.wo_a.weight.detach().view(n_groups, o_rank, -1).contiguous()
            module._gaudirt_wo_a = gaudirt.mark_static(wo_a_w)

            comp = getattr(module, "compressor", None)
            if comp is not None and getattr(comp, "use_fused_gate", False) and hasattr(comp, "wkv_gate"):
                hd = comp.wkv_gate.weight.shape[0] // 2
                comp._gaudirt_wkv = gaudirt.mark_static(comp.wkv_gate.weight.detach()[:hd].contiguous())
                comp._gaudirt_wgate = gaudirt.mark_static(comp.wkv_gate.weight.detach()[hd:].contiguous())

    if hasher is not None and stager_tables:
        stager_tables.sort(key=lambda item: item[0])
        return HostTableStager(hasher, [t for _, t in stager_tables], target_device)
    return None
