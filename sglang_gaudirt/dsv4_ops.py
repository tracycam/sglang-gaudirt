"""GaudiRT OOT primitives and load-time preparation for DeepSeek-V4 / V4.1."""

from __future__ import annotations

import ctypes
import os
import threading

import gaudirt
import torch


def build_rope_tables_from_freqs_cis(freqs_cis: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dual FP32 [max_pos, 128] RoPE tables from complex or real [max_pos, 32] freqs_cis.

    Returns:
      - rope_table: cos in cols [32..63], sin in cols [96..127] (for gk_rope_tail_bf16_v1).
      - rope_pairs: duplicated pairs [c0,c0,...] in [0..63], [s0,s0,...] in [64..127]
        (for gk_rope_last64_bf16_v1 used by indexer/key_source).
    """
    fc = freqs_cis.detach().cpu()
    if torch.is_complex(fc):
        cos_t = fc.real.to(torch.float32).contiguous()
        sin_t = fc.imag.to(torch.float32).contiguous()
    elif fc.ndim == 2 and fc.shape[1] == 64:
        cos_t = fc[:, 0::2].to(torch.float32).contiguous()
        sin_t = fc[:, 1::2].to(torch.float32).contiguous()
    elif fc.ndim == 3 and fc.shape[-1] == 2:
        cos_t = fc[..., 0].to(torch.float32).contiguous()
        sin_t = fc[..., 1].to(torch.float32).contiguous()
    else:
        raise ValueError(f"GaudiRT DSV4: unsupported freqs_cis shape={tuple(fc.shape)} dtype={fc.dtype}")
    max_pos, half = cos_t.shape
    if half != 32:
        raise ValueError(f"GaudiRT DSV4: expected rotary half-dim 32 (rope_dim=64), got {half}")

    rope_table = torch.zeros((max_pos, 128), dtype=torch.float32)
    rope_table[:, 32:64] = cos_t
    rope_table[:, 96:128] = sin_t

    rope_pairs = torch.zeros((max_pos, 128), dtype=torch.float32)
    rope_pairs[:, 0:64:2] = cos_t
    rope_pairs[:, 1:64:2] = cos_t
    rope_pairs[:, 64:128:2] = sin_t
    rope_pairs[:, 65:128:2] = sin_t

    return (
        gaudirt.mark_static(rope_table.to(device=device).contiguous()),
        gaudirt.mark_static(rope_pairs.to(device=device).contiguous()),
    )


class GaudiRTMhcOps:
    """Out-of-tree mHC ops backed by GaudiRT BucketProgram kernels."""

    def mix_stats(self, hc, x: torch.Tensor):
        cfg = hc.cfg
        x_flat = x.flatten(1)
        fn = getattr(hc.fn, "_gaudirt_hc_split_bf16", None)
        if fn is None:
            fn = hc.fn
        return torch.ops.gaudirt.mhc_mix_stats(
            x_flat,
            fn,
            hc.scale,
            hc.base,
            float(cfg.rms_eps),
            float(cfg.eps),
            float(cfg.eps),
            2.0,
            int(cfg.sinkhorn_iters),
        )

    def combine(self, x_flat: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        return torch.ops.gaudirt.mhc_combine(x_flat, pre.reshape(-1, 4))

    def post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        out_flat = torch.ops.gaudirt.mhc_post(
            x,
            residual.flatten(1),
            post_mix.reshape(-1, 4),
            comb.reshape(-1, 16),
        )
        return out_flat.view(-1, residual.shape[1], residual.shape[2])


_MHC_OPS = GaudiRTMhcOps()


def get_mhc_ops() -> GaudiRTMhcOps:
    return _MHC_OPS


def apply_dsv4_rope_tail(
    x: torch.Tensor,
    layer,
    positions: torch.Tensor,
    *,
    inverse: bool = False,
    quant_fp8_g32: bool = False,
) -> torch.Tensor:
    table = getattr(layer, "_gaudirt_rope_table", None)
    if table is None:
        table, pairs = build_rope_tables_from_freqs_cis(layer.freqs_cis, x.device)
        layer._gaudirt_rope_table = table
        layer._gaudirt_rope_pairs = pairs
    out = torch.ops.gaudirt.rope_tail(
        x, table, positions, int(layer.qk_rope_head_dim), bool(inverse)
    )
    if quant_fp8_g32:
        out = torch.ops.gaudirt.act_qdq_fp8_g32(out)
    return out


def apply_dsv4_wo_a(o: torch.Tensor, wo_a: torch.Tensor) -> torch.Tensor:
    return torch.ops.gaudirt.grouped_linear(torch.ops.gaudirt.act_qdq_fp8_g32(o), wo_a)


def apply_silu_and_mul_clamp(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    return torch.ops.gaudirt.silu_and_mul(gate_up, float(limit))


def apply_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: torch.Tensor | None = None,
    image_token_id: int | None = None,
) -> torch.Tensor:
    gp = getattr(q_weight, "_gaudirt_gate_product", None)
    if gp is None:
        gp = (q_weight.float() * k_weight.float()).contiguous()
    out = torch.ops.gaudirt.engram_gate(x, kv, gp, float(eps), float(clamp_value))
    # Multimodal image tokens preserve the un-gated residual; skip when text-only.
    if input_ids is not None and image_token_id is not None and getattr(x, "_gaudirt_has_mm", False):
        out = torch.where((input_ids == int(image_token_id))[:, None, None], x, out)
    return out


def _split_hc_fn_bf16(fn_param: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Split FP32 [24, 4*W] mHC projection weight into BF16 [48, 4*W] ([hi; lo])."""
    fn_cpu = fn_param.detach().cpu().to(torch.float32).contiguous()
    if fn_cpu.ndim != 2 or fn_cpu.shape[0] != 24:
        raise ValueError(f"GaudiRT DSV4 mHC: expected [24, 4*W] fn, got {tuple(fn_cpu.shape)}")
    hi = fn_cpu.to(torch.bfloat16)
    lo = (fn_cpu - hi.to(torch.float32)).to(torch.bfloat16)
    split = torch.cat([hi, lo], dim=0).contiguous()
    return gaudirt.mark_static(split.to(device=device))


class Dsv4EngramState:
    """Pre-forward CPU host-RAM Engram hasher & stager (zero HBM table footprint)."""

    def __init__(self, hasher, engram_layers: list, device: torch.device):
        self.hasher = hasher
        self.engram_layers = engram_layers
        self.device = device
        self._e4m3_lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
        self._e8m0_lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(torch.float32)
        self._idle_zeros: dict[int, list[torch.Tensor]] = {}
        self._pread_fds: dict[str, int] = {}
        self._mmap_pread: dict[int, tuple[int, int, int, int, int, int, int, int]] = {}
        # Move tiny hasher metadata tensors to CPU once so pre-forward hashing runs
        # without any device-to-host sync or FX graph breaks.
        for attr in ("token_map", "multipliers", "primes", "offsets", "history"):
            t = getattr(hasher, attr, None)
            if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                setattr(hasher, attr, t.detach().to(device="cpu").contiguous())
        self._init_mmap_backing()

    @staticmethod
    def _resolve_proc_maps(ptrs: list[int]) -> dict[int, tuple[str, int]]:
        out: dict[int, tuple[str, int]] = {}
        if not ptrs:
            return out
        try:
            with open("/proc/self/maps", "r", encoding="utf-8") as mf:
                for line in mf:
                    parts = line.split(None, 5)
                    if len(parts) < 6:
                        continue
                    path = parts[5].strip()
                    if not path.startswith("/") or path.endswith(" (deleted)"):
                        continue
                    lo_s, hi_s = parts[0].split("-")
                    lo, hi = int(lo_s, 16), int(hi_s, 16)
                    base_off = int(parts[2], 16)
                    for ptr in ptrs:
                        if lo <= ptr < hi and ptr not in out:
                            out[ptr] = (path, base_off + (ptr - lo))
                    if len(out) == len(ptrs):
                        break
        except OSError:
            return {}
        return out

    def _init_mmap_backing(self) -> None:
        # For file-backed mmap Engram tables:
        # 1. Advise MADV_RANDOM / POSIX_FADV_RANDOM on all ranks to prevent 128 KB
        #    kernel readahead amplification on random 256-byte row lookups.
        # 2. Bind direct os.pread() offsets (zero per-process minor PTE page faults
        #    and zero 4KB TLB pollution across 8 workers).
        # 3. On rank 0 only, asynchronously warm any cold chunks into host page cache
        #    using mincore + sequential pread whenever MemAvailable has >= 64 GiB headroom.
        mmap_embeds: list = []
        ptrs: list[int] = []
        regions: list[tuple[int, int]] = []
        total_bytes = 0
        for layer in self.engram_layers:
            emb = getattr(layer, "embed", None)
            ht = getattr(emb, "host_table", None)
            if ht is None or getattr(ht, "layout", None) != "mmap":
                continue
            w = getattr(emb, "weight", None)
            s = getattr(emb, "scale", None)
            if not (
                isinstance(w, torch.Tensor) and w.device.type == "cpu" and w.is_contiguous() and w.ndim == 2
                and isinstance(s, torch.Tensor) and s.device.type == "cpu" and s.is_contiguous() and s.ndim == 2
            ):
                continue
            mmap_embeds.append((emb, w, s))
            w_ptr, s_ptr = int(w.data_ptr()), int(s.data_ptr())
            w_bytes = int(w.numel()) * int(w.element_size())
            s_bytes = int(s.numel()) * int(s.element_size())
            ptrs.extend((w_ptr, s_ptr))
            regions.extend(((w_ptr, w_bytes), (s_ptr, s_bytes)))
            total_bytes += w_bytes + s_bytes
        if not mmap_embeds:
            return

        page_size = os.sysconf("SC_PAGE_SIZE")
        libc = None
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            libc.madvise.restype = ctypes.c_int
            libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            libc.mincore.restype = ctypes.c_int
            madv_random = 1
            for base, length in regions:
                aligned = base & ~(page_size - 1)
                libc.madvise(ctypes.c_void_p(aligned), ctypes.c_size_t((base + length) - aligned), madv_random)
        except Exception:
            libc = None

        resolved = self._resolve_proc_maps(ptrs)
        prefetch_jobs: list[tuple[str, int, int, int]] = []
        for emb, w, s in mmap_embeds:
            rw = resolved.get(int(w.data_ptr()))
            rs = resolved.get(int(s.data_ptr()))
            if rw is None or rs is None:
                continue
            w_path, w_off = rw
            s_path, s_off = rs
            try:
                for path in (w_path, s_path):
                    if path not in self._pread_fds:
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                        except OSError:
                            pass
                        self._pread_fds[path] = fd
            except OSError:
                continue
            fd_w = self._pread_fds[w_path]
            fd_s = self._pread_fds[s_path]
            w_cols = int(w.shape[1])
            s_cols = int(s.shape[1])
            w_row_bytes = w_cols * int(w.element_size())
            s_row_bytes = s_cols * int(s.element_size())
            self._mmap_pread[id(emb)] = (fd_w, w_off, w_row_bytes, fd_s, s_off, s_row_bytes, w_cols, s_cols)
            prefetch_jobs.append((w_path, w_off, int(w.data_ptr()), int(w.numel()) * int(w.element_size())))
            prefetch_jobs.append((s_path, s_off, int(s.data_ptr()), int(s.numel()) * int(s.element_size())))

        if getattr(self.device, "index", 0) != 0 or not prefetch_jobs:
            return
        avail_bytes = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        avail_bytes = int(line.split()[1]) * 1024
                        break
        except OSError:
            return
        if avail_bytes < total_bytes + (64 << 30):
            return

        def _warm_worker() -> None:
            chunk = 64 * 1024 * 1024
            read_step = 8 * 1024 * 1024
            seq_fds: dict[str, int] = {}
            try:
                for path, file_off, mem_ptr, length in prefetch_jobs:
                    if path not in seq_fds:
                        sfd = os.open(path, os.O_RDONLY)
                        try:
                            os.posix_fadvise(sfd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                        except OSError:
                            pass
                        seq_fds[path] = sfd
                    fd = seq_fds[path]
                    pos = 0
                    while pos < length:
                        span = min(chunk, length - pos)
                        need_read = True
                        if libc is not None:
                            aligned = (mem_ptr + pos) & ~(page_size - 1)
                            span_al = (mem_ptr + pos + span) - aligned
                            npages = (span_al + page_size - 1) // page_size
                            vec = (ctypes.c_ubyte * npages)()
                            if libc.mincore(ctypes.c_void_p(aligned), ctypes.c_size_t(span_al), vec) == 0:
                                if all(b & 1 for b in vec):
                                    need_read = False
                        if need_read:
                            end = pos + span
                            cur = pos
                            while cur < end:
                                n = min(read_step, end - cur)
                                os.pread(fd, n, file_off + cur)
                                cur += n
                        pos += span
            except OSError:
                return
            finally:
                for sfd in seq_fds.values():
                    try:
                        os.close(sfd)
                    except OSError:
                        pass

        threading.Thread(target=_warm_worker, name="dsv4-engram-prefetch", daemon=True).start()

    def __del__(self) -> None:
        for fd in getattr(self, "_pread_fds", {}).values():
            try:
                os.close(fd)
            except OSError:
                pass

    def _get_idle_zeros(self, num_tokens: int, n_hash_cols: int) -> list[torch.Tensor]:
        cached = self._idle_zeros.get(num_tokens)
        if cached is not None:
            return cached
        tensors = [
            torch.zeros(
                (num_tokens, n_hash_cols, layer.embed.dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for layer in self.engram_layers
        ]
        if num_tokens <= 64 and len(self._idle_zeros) < 16:
            self._idle_zeros[num_tokens] = tensors
        return tensors

    def stage_for_batch(self, input_ids: torch.Tensor, forward_batch) -> list[torch.Tensor]:
        num_tokens = int(input_ids.shape[0])
        n_hash_cols = int(self.hasher.offsets.shape[1])
        if num_tokens == 0:
            return [
                torch.empty(
                    (0, n_hash_cols, layer.embed.dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for layer in self.engram_layers
            ]

        mode = forward_batch.forward_mode
        orig_mode = getattr(forward_batch, "_original_forward_mode", None)
        is_idle = mode.is_idle() or (orig_mode is not None and orig_mode.is_idle())
        if is_idle:
            return self._get_idle_zeros(num_tokens, n_hash_cols)

        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64)
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        if mode.is_decode() and seq_lens_cpu is not None and int(seq_lens_cpu.shape[0]) <= num_tokens:
            pos_cpu = seq_lens_cpu.to(dtype=torch.int64).clamp_min(0)
        else:
            pos_cpu = forward_batch.positions.detach().to(device="cpu", dtype=torch.int64)
        if int(pos_cpu.shape[0]) < num_tokens:
            pad_pos = torch.zeros((num_tokens,), dtype=torch.int64)
            pad_pos[: int(pos_cpu.shape[0])] = pos_cpu
            pos_cpu = pad_pos
        elif int(pos_cpu.shape[0]) > num_tokens:
            pos_cpu = pos_cpu[:num_tokens]
        req_slots_mirror = getattr(forward_batch, "req_pool_indices_cpu", None)
        if req_slots_mirror is not None and int(req_slots_mirror.shape[0]) == int(forward_batch.req_pool_indices.shape[0]):
            req_slots_cpu = req_slots_mirror.to(dtype=torch.int64)
        else:
            req_slots_cpu = forward_batch.req_pool_indices.detach().to(device="cpu", dtype=torch.int64)
        if mode.is_decode() and int(req_slots_cpu.shape[0]) < num_tokens:
            pad_slots = torch.full((num_tokens,), int(self.hasher.pad_row), dtype=torch.int64)
            pad_slots[: int(req_slots_cpu.shape[0])] = req_slots_cpu
            req_slots_cpu = pad_slots
        bs = int(req_slots_cpu.shape[0])
        n = int(self.hasher.max_ngram_size)

        from sglang.kernels.ops.embeddings.engram_hash import MODE_DECODE, MODE_EXTEND, MODE_VERIFY

        if self.hasher.history is not None and self.hasher.history.device.type != "cpu":
            self.hasher.history = self.hasher.history.detach().to(device="cpu").contiguous()
        history = self.hasher.history
        hist_via_slots = True
        orig_num = getattr(forward_batch, "_original_num_tokens", None)
        real_tokens = min(int(orig_num), num_tokens) if orig_num is not None else num_tokens

        num_real, block, row, starts = real_tokens, 1, None, None
        req_slots_hist = req_slots_cpu
        if mode.is_decode():
            kmode = MODE_DECODE
            if real_tokens < bs:
                commit_rows = req_slots_cpu.clone()
                commit_rows[real_tokens:] = self.hasher.pad_row
            else:
                commit_rows = req_slots_cpu
            commit_last = None
        elif mode.is_target_verify():
            block = int(forward_batch.spec_info.draft_token_num)
            kmode = MODE_VERIFY
            commit_rows = commit_last = None
        else:
            lens_cpu_list = forward_batch.extend_seq_lens_cpu
            if lens_cpu_list is not None:
                lens = torch.tensor(lens_cpu_list, dtype=torch.int64)
            else:
                lens = forward_batch.extend_seq_lens.detach().to(device="cpu", dtype=torch.int64)
            bs_eff = int(lens.shape[0])
            orig_bs = getattr(forward_batch, "_original_batch_size", None)
            if orig_bs is not None:
                bs_eff = min(bs_eff, int(orig_bs))
                lens = lens[:bs_eff]
            if forward_batch.engram_history is not None:
                history = forward_batch.engram_history.detach().to(device="cpu")
                hist_via_slots = False
                if int(history.shape[0]) < bs_eff:
                    bs_eff = int(history.shape[0])
                    lens = lens[:bs_eff]
            req_slots_hist = req_slots_cpu[:bs_eff]
            starts = torch.zeros_like(lens)
            if bs_eff > 1:
                starts[1:] = torch.cumsum(lens[:-1], dim=0)
            row = torch.repeat_interleave(torch.arange(bs_eff, dtype=torch.int64), lens)
            num_real = min(real_tokens, int(row.shape[0]))
            row = row[:num_real]
            kmode = MODE_EXTEND
            commit_rows = torch.where(
                lens > 0, req_slots_hist, torch.tensor(self.hasher.pad_row, dtype=torch.int64)
            )
            commit_last = (starts + lens - 1).clamp(0, num_tokens - 1)

        # Upstream _torch_hash_ids builds full [num_tokens, n] tokens for MODE_DECODE
        # and then appends (num_tokens - num_real) rows if num_real < num_tokens; pass
        # num_tokens for MODE_DECODE so tokens and blocked always match [num_tokens, n].
        hash_num_real = num_tokens if kmode == MODE_DECODE else num_real
        hash_ids, tokens = self.hasher._torch_hash_ids(
            ids_cpu,
            pos_cpu,
            kmode,
            history[req_slots_hist] if hist_via_slots else history,
            hash_num_real,
            block,
            row,
            starts,
        )
        if commit_rows is not None:
            last_tokens = tokens if commit_last is None else tokens[commit_last]
            if not mode.is_decode():
                out_loc = forward_batch.out_cache_loc
                if out_loc is not None:
                    out_loc_cpu = out_loc.detach().to(device="cpu")
                    if commit_last is not None:
                        out_loc_cpu = out_loc_cpu[commit_last]
                    commit_rows = torch.where(
                        out_loc_cpu == 0,
                        torch.tensor(self.hasher.pad_row, dtype=torch.int64),
                        commit_rows,
                    )
            self.hasher.history[commit_rows] = (
                last_tokens[:, : n - 1].flip(-1).to(self.hasher.history.dtype)
            )

        cpu_vals: list[torch.Tensor] = []
        active_rows = min(real_tokens, num_tokens)
        for layer in self.engram_layers:
            emb = layer.embed
            idx = hash_ids[:active_rows, layer.layer_hash_index]  # [active_rows, n_hash_cols] on CPU
            flat_ids = idx.reshape(-1).to(torch.int64)
            if emb.host_table is None:
                raise RuntimeError(
                    "GaudiRT DSV4 Engram requires host-RAM shared table "
                    "(SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1)"
                )
            if flat_ids.numel() == 0:
                vals = torch.empty((0, emb.dim), dtype=torch.bfloat16)
            elif emb.host_table.layout in ("shared", "mmap"):
                pread_info = self._mmap_pread.get(id(emb))
                if pread_info is not None:
                    fd_w, off_w, w_rb, fd_s, off_s, s_rb, w_cols, s_cols = pread_info
                    n_rows = int(flat_ids.numel())
                    w_buf = bytearray(n_rows * w_rb)
                    s_buf = bytearray(n_rows * s_rb)
                    w_mv = memoryview(w_buf)
                    s_mv = memoryview(s_buf)
                    for i, r in enumerate(flat_ids.tolist()):
                        w_mv[i * w_rb : (i + 1) * w_rb] = os.pread(fd_w, w_rb, off_w + r * w_rb)
                        s_mv[i * s_rb : (i + 1) * s_rb] = os.pread(fd_s, s_rb, off_s + r * s_rb)
                    w_u8 = torch.frombuffer(w_buf, dtype=torch.uint8).view(n_rows, w_cols)
                    s_u8 = torch.frombuffer(s_buf, dtype=torch.uint8).view(n_rows, s_cols)
                else:
                    w_u8 = emb.weight[flat_ids].view(torch.uint8)
                    s_u8 = emb.scale[flat_ids].view(torch.uint8)
                vals = (
                    self._e4m3_lut[w_u8.to(torch.int64)].unflatten(-1, (-1, 32))
                    * self._e8m0_lut[s_u8.to(torch.int64)].unsqueeze(-1)
                ).flatten(-2).to(torch.bfloat16)
            else:
                local = flat_ids - emb.row_start
                owned = (local >= 0) & (local < emb.rows)
                local = local.clamp(0, max(0, emb.rows - 1))
                w_rows = emb.weight[local]
                s_rows = emb.scale[local]
                vals = (
                    self._e4m3_lut[w_rows.view(torch.uint8).to(torch.int64)].unflatten(-1, (-1, 32))
                    * self._e8m0_lut[s_rows.view(torch.uint8).to(torch.int64)].unsqueeze(-1)
                ).flatten(-2).to(torch.bfloat16)
                vals.masked_fill_(~owned.unsqueeze(-1), 0)
            active_out = vals.view(active_rows, n_hash_cols, emb.dim)
            if active_rows < num_tokens:
                full_out = torch.zeros((num_tokens, n_hash_cols, emb.dim), dtype=torch.bfloat16)
                full_out[:active_rows] = active_out
                cpu_vals.append(full_out)
            else:
                cpu_vals.append(active_out)
        if len(cpu_vals) == 1:
            return [cpu_vals[0].contiguous().to(device=self.device, non_blocking=True)]
        if all(v.shape == cpu_vals[0].shape for v in cpu_vals):
            packed = torch.stack(cpu_vals, dim=0).contiguous().to(device=self.device, non_blocking=True)
            return list(packed.unbind(0))
        return [v.contiguous().to(device=self.device, non_blocking=True) for v in cpu_vals]


def prepare_model_dsv4_static_bindings(model: torch.nn.Module) -> Dsv4EngramState | None:
    """Pre-stage DSV4 mHC BF16-split weights, dual RoPE tables, Engram gate products & CPU stager."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return None
    is_dsv4 = any(hasattr(layer, "hc_attn_fn") for layer in layers)
    if not is_dsv4:
        return None

    rope_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def get_rope_pair(freqs_cis: torch.Tensor, dev: torch.device):
        key = id(freqs_cis)
        pair = rope_cache.get(key)
        if pair is None:
            pair = build_rope_tables_from_freqs_cis(freqs_cis, dev)
            rope_cache[key] = pair
        return pair

    engram_layers = []
    device = None
    for layer in layers:
        if hasattr(layer, "hc_attn_fn"):
            dev = layer.hc_attn_fn.device
            device = dev
            for name in ("hc_attn_fn", "hc_ffn_fn"):
                fn_p = getattr(layer, name, None)
                if fn_p is not None and not hasattr(fn_p, "_gaudirt_hc_split_bf16"):
                    fn_p._gaudirt_hc_split_bf16 = _split_hc_fn_bf16(fn_p, dev)
            for name in ("hc_attn_scale", "hc_ffn_scale", "hc_attn_base", "hc_ffn_base"):
                t = getattr(layer, name, None)
                if t is not None:
                    gaudirt.mark_static(t)
        # Pre-populate lazy boundaries, cached methods, and @cached_property
        # attributes before first Dynamo capture so call 1 does not mutate
        # module __dict__ and force a full-model recompile on call 2.
        init_boundaries = getattr(layer, "_init_boundaries", None)
        if callable(init_boundaries):
            init_boundaries()
        for prop_name in ("_can_fuse_attn_mhc", "_can_fuse_ffn_mhc"):
            if hasattr(type(layer), prop_name):
                getattr(layer, prop_name)

        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            if hasattr(type(attn), "use_flashinfer_mxfp8_wo_b"):
                getattr(attn, "use_flashinfer_mxfp8_wo_b")
            accepts_swizzled = getattr(attn, "accepts_mxfp8_swizzled_input", None)
            if callable(accepts_swizzled):
                accepts_swizzled()
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for prop_name in ("_routed_mxfp8_prequant_static_enabled", "mega_gate_supported"):
                if hasattr(type(mlp), prop_name):
                    getattr(mlp, prop_name)
        if attn is not None and hasattr(attn, "freqs_cis"):
            dev = attn.attn_sink.device
            device = dev
            rt, rp = get_rope_pair(attn.freqs_cis, dev)
            attn._gaudirt_rope_table = rt
            attn._gaudirt_rope_pairs = rp
            gaudirt.mark_static(attn.attn_sink)
            if getattr(attn, "compressor", None) is not None:
                c_fc = getattr(attn.compressor, "freqs_cis", attn.freqs_cis)
                crt, crp = get_rope_pair(c_fc, dev)
                attn.compressor._gaudirt_rope_table = crt
                attn.compressor._gaudirt_rope_pairs = crp
            if getattr(attn, "indexer", None) is not None:
                i_fc = getattr(attn.indexer, "freqs_cis", attn.freqs_cis)
                irt, irp = get_rope_pair(i_fc, dev)
                attn.indexer._gaudirt_rope_table = irt
                attn.indexer._gaudirt_rope_pairs = irp

        engram = getattr(layer, "engram", None)
        if engram is not None:
            dev = engram.q_weight.device
            device = dev
            gp = (engram.q_weight.detach().float() * engram.k_weight.detach().float()).contiguous()
            engram.q_weight._gaudirt_gate_product = gaudirt.mark_static(gp)
            engram_layers.append(engram)

    hasher = getattr(inner, "engram_hasher", None)
    if hasher is not None and engram_layers and device is not None:
        return Dsv4EngramState(hasher, engram_layers, device)
    return None
