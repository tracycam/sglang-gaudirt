"""Paged attention backend delegating plan/run cleanly to FlashInferGaudi."""

import weakref

import torch
from flashinfer_gaudi.paged import PagedAttentionPlan

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from .kv_pool import GaudiRTMHATokenToKVPool


def _inclusive_sliding_window(window_size):
    if window_size is not None and int(window_size) >= 0:
        return int(window_size) + 1
    return -1


class GaudiRTPagedAttnBackend(AttentionBackend):
    def __init__(self, model_runner):
        self._model_runner_ref = weakref.ref(model_runner)
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        pool = getattr(self.token_to_kv_pool, "full_kv_pool", self.token_to_kv_pool)
        if not isinstance(pool, GaudiRTMHATokenToKVPool):
            raise ValueError("GaudiRT attention requires its head-major MHA KV pool")
        self.kv_backing_pool = pool
        if pool.dtype != torch.bfloat16 or pool.v_head_dim != pool.head_dim:
            raise ValueError("GaudiRT attention requires matching BF16 K/V heads")
        ps = getattr(model_runner, "ps", None)
        if ps is not None:
            tp_size = ps.tp_size
        else:
            from sglang.srt.runtime_context import get_parallel

            tp_size = get_parallel().tp_size
        if tp_size not in (1, 2, 4, 8):
            raise ValueError("GaudiRT attention supports tensor parallel sizes 1, 2, 4, and 8")
        self.query_heads = model_runner.model_config.get_num_attention_heads(tp_size)
        if self.query_heads <= 0 or self.query_heads % pool.head_num:
            raise ValueError("GaudiRT attention requires an integral GQA head ratio")
        self.vocabulary = model_runner.model_config.vocab_size
        if not isinstance(self.vocabulary, int) or self.vocabulary <= 0:
            raise ValueError("GaudiRT attention requires a positive model vocabulary")
        self.plan = PagedAttentionPlan(self.query_heads, pool.head_num, pool.head_dim, self.vocabulary)
        self.forward_batch = None
        self.swa_window = _inclusive_sliding_window(getattr(model_runner, "sliding_window_size", None))
        self._swa_windows = None

    # Compatibility properties forwarding to canonical FlashInferGaudi plan state
    @property
    def metadata(self):
        return self.plan.metadata

    @property
    def positions(self):
        return self.plan.positions

    @property
    def last_token_indices(self):
        return self.plan.last_token_indices

    @property
    def rotary_positions(self):
        return self.plan.rotary_positions

    @property
    def rotary_header(self):
        return self.plan.rotary_header

    @property
    def rotary_context(self):
        return self.plan.rotary_context

    def _ensure_swa_windows(self):
        if self._swa_windows is not None:
            return self._swa_windows
        mr = self._model_runner_ref()
        wins = set()
        if self.swa_window > 0:
            wins.add(self.swa_window)
        model = getattr(mr, "model", None) if mr is not None else None
        if model is None:
            return tuple(sorted(wins))
        for mod in model.modules():
            w = _inclusive_sliding_window(getattr(mod, "sliding_window_size", None))
            if w > 0:
                wins.add(w)
        self._swa_windows = tuple(sorted(wins))
        return self._swa_windows

    def init_forward_metadata(self, forward_batch):
        self.forward_batch = None
        if forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.SPLIT_PREFILL):
            prefixes = forward_batch.extend_prefix_lens_cpu
            lengths = forward_batch.extend_seq_lens_cpu
            if prefixes is None or lengths is None:
                raise ValueError("GaudiRT attention requires host extend lengths")
            if isinstance(prefixes, torch.Tensor):
                prefixes = prefixes.tolist()
            if isinstance(lengths, torch.Tensor):
                lengths = lengths.tolist()
        elif forward_batch.forward_mode == ForwardMode.DECODE:
            if forward_batch.seq_lens_cpu is None or forward_batch.seq_lens_cpu.device.type != "cpu":
                raise ValueError("GaudiRT attention requires host decode sequence lengths")
            if forward_batch.positions.device.type == "cpu":
                if forward_batch.positions.dtype != torch.int64:
                    raise ValueError("GaudiRT attention requires host int64 decode positions")
                prefixes = forward_batch.positions.tolist()
            else:
                prefixes = [int(length) - 1 for length in forward_batch.seq_lens_cpu.tolist()]
            lengths = [1] * len(prefixes)
        else:
            raise ValueError(
                f"GaudiRT attention does not support forward mode {forward_batch.forward_mode}"
            )
        pool = self.kv_backing_pool
        use_fused = (
            forward_batch.forward_mode == ForwardMode.DECODE
            or forward_batch.positions.device.type == "cpu"
        )
        self.plan.plan_scheduler(
            out_cache_loc=forward_batch.out_cache_loc,
            req_pool_indices=forward_batch.req_pool_indices,
            positions=forward_batch.positions,
            req_to_token=self.req_to_token_pool.req_to_token,
            prefixes=prefixes,
            lengths=lengths,
            kv_slots=pool.get_key_buffer(pool.start_layer).size(0),
            input_ids=forward_batch.input_ids,
            use_fused=use_fused,
            swa_windows=self._ensure_swa_windows(),
        )
        if use_fused:
            forward_batch.positions = self.plan.positions
        if self.plan.tokens is not None:
            forward_batch.input_ids = self.plan.tokens
        self.forward_batch = forward_batch

    def mark_capture_inputs(self):
        """Declare symbolic metadata dims when the model graph is captured."""
        self.plan.mark_capture_inputs()
        if self.forward_batch is not None:
            mrope_pos = getattr(self.forward_batch, "mrope_positions", None)
            if isinstance(mrope_pos, torch.Tensor) and mrope_pos.ndim == 2:
                torch._dynamo.mark_dynamic(mrope_pos, 1)

    def _forward(self, q, k, v, layer, forward_batch, save_kv_cache, kwargs):
        if not self.plan.is_initialized or forward_batch is not self.forward_batch:
            raise RuntimeError("GaudiRT attention metadata is not initialized for this batch")
        if not save_kv_cache or kwargs or k is None or v is None:
            raise ValueError("GaudiRT attention requires Q/K/V and KV writes")
        if (layer.attn_type != AttentionType.DECODER or layer.is_cross_attention or
                layer.qk_head_dim != layer.v_head_dim or layer.k_scale is not None or
                layer.v_scale is not None):
            raise ValueError("GaudiRT attention supports unquantized causal decoder attention only")
        return self.plan.run(
            q,
            k,
            v,
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            scale=layer.scaling,
            softcap=float(layer.logit_cap or 0.0),
            sliding_window=_inclusive_sliding_window(layer.sliding_window_size),
        )

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)
