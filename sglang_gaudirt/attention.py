"""Paged attention using SGLang's real request and KV pools directly on GaudiRT."""

import weakref

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from .kv_pool import (
    GaudiRTDSAMHATokenToKVPool,
    GaudiRTMHATokenToKVPool,
    GaudiRTMLAMHATokenToKVPool,
)

_GAUDIRT_KV_POOL_TYPES = (
    GaudiRTMHATokenToKVPool,
    GaudiRTMLAMHATokenToKVPool,
    GaudiRTDSAMHATokenToKVPool,
)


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
        if not isinstance(pool, _GAUDIRT_KV_POOL_TYPES):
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
        self.metadata = None
        self.forward_batch = None
        self.positions = None
        self.rotary_positions = None
        self.rotary_header = None
        self.rotary_context = None
        self.row_locations = None
        self.row_requests = None
        self.attention_plan = None
        self.swa_window = _inclusive_sliding_window(getattr(model_runner, "sliding_window_size", None))
        self.swa_attention_plan = None
        self._swa_windows = None
        self.swa_attention_plans = {}
        self.last_token_indices = None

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
        self.metadata = self.forward_batch = self.positions = None
        self.rotary_positions = self.rotary_header = self.rotary_context = None
        self.row_locations = self.row_requests = self.attention_plan = None
        self.swa_attention_plan = None
        self.swa_attention_plans = {}
        self.last_token_indices = None
        if forward_batch.forward_mode.is_extend():
            prefixes = forward_batch.extend_prefix_lens_cpu
            lengths = forward_batch.extend_seq_lens_cpu
            if prefixes is None or lengths is None:
                raise ValueError("GaudiRT attention requires host extend lengths")
            if isinstance(prefixes, torch.Tensor):
                prefixes = prefixes.tolist()
            if isinstance(lengths, torch.Tensor):
                lengths = lengths.tolist()
        elif forward_batch.forward_mode.is_decode():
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
        has_tokens = forward_batch.input_ids is not None
        token_arg = forward_batch.input_ids if has_tokens else None
        vocab_arg = self.vocabulary if has_tokens else 0
        arguments = (forward_batch.out_cache_loc, forward_batch.req_pool_indices, forward_batch.positions,
                     self.req_to_token_pool.req_to_token, prefixes, lengths,
                     pool.get_key_buffer(pool.start_layer).size(0), token_arg, vocab_arg)
        use_fused = (forward_batch.forward_mode == ForwardMode.DECODE or
                     forward_batch.positions.device.type == "cpu")
        if use_fused:
            self.metadata = torch.classes.gaudirt.PagedMetadata._from_scheduler_fused(
                *arguments, self.query_heads, pool.head_num, pool.head_dim
            )
            forward_batch.positions = self.metadata.model_positions()
        else:
            self.metadata = torch.classes.gaudirt.PagedMetadata._from_scheduler(*arguments)
        if has_tokens:
            (tokens, self.last_token_indices, self.rotary_positions, self.rotary_header,
             self.row_locations, self.row_requests, self.attention_plan, self.rotary_context) = \
                self.metadata.forward_tensors(self.query_heads, pool.head_num, pool.head_dim)
            tokens._gaudirt_validated_vocab = self.vocabulary
            self.last_token_indices._gaudirt_validated_rows = tokens.numel()
            forward_batch.input_ids = tokens
        else:
            self.last_token_indices = self.metadata.last_token_indices()
            self.rotary_positions = self.metadata.rotary_positions()
            self.rotary_header = self.metadata.rotary_header()
            self.row_locations = self.metadata.row_locations()
            self.row_requests = self.metadata.row_requests()
            self.attention_plan = self.metadata.attention_plan(self.query_heads, pool.head_num, pool.head_dim)
            self.rotary_context = self.metadata.context()
            self.last_token_indices._gaudirt_validated_rows = self.metadata.rows()
        swa_windows = self._ensure_swa_windows()
        if swa_windows and hasattr(self.metadata, "attention_plan_for"):
            for w in swa_windows:
                self.swa_attention_plans[w] = self.metadata.attention_plan_for(
                    self.query_heads, pool.head_num, pool.head_dim, w
                )
            self.swa_attention_plan = self.swa_attention_plans.get(
                self.swa_window, next(iter(self.swa_attention_plans.values()), None)
            )
        self.forward_batch = forward_batch
        self.positions = forward_batch.positions
        # Await any in-flight HiCache L2->HBM layer transfers before launching the
        # compiled FX BucketProgram (which executes without per-layer Python hooks).
        for pool_obj in (self.token_to_kv_pool, self.kv_backing_pool):
            counter = getattr(pool_obj, "layer_transfer_counter", None)
            if counter is not None and counter.consumer_index >= 0:
                counter.wait_until(counter.num_layers - 1)
                break

    def _kv_buffers_for_layer(self, layer_id: int):
        pool = self.token_to_kv_pool
        if hasattr(pool, "_transfer_full_attention_id") and hasattr(pool, "full_kv_pool"):
            backing = pool.full_kv_pool
            idx = pool._transfer_full_attention_id(layer_id) - backing.start_layer
            return backing.k_buffer[idx], backing.v_buffer[idx]
        if hasattr(pool, "k_buffer") and hasattr(pool, "v_buffer"):
            idx = layer_id - pool.start_layer
            return pool.k_buffer[idx], pool.v_buffer[idx]
        return pool.get_key_buffer(layer_id), pool.get_value_buffer(layer_id)

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def mark_capture_inputs(self):
        """Declare symbolic metadata only when the model graph is captured."""
        torch._dynamo.mark_dynamic(self.last_token_indices, 0)
        if self.forward_batch.input_ids is not None:
            torch._dynamo.mark_dynamic(self.forward_batch.input_ids, 0)
        torch._dynamo.mark_dynamic(self.attention_plan, 0)
        for plan in self.swa_attention_plans.values():
            torch._dynamo.mark_dynamic(plan, 0)
        for tensor in (self.rotary_positions, self.row_locations, self.row_requests):
            torch._dynamo.mark_dynamic(tensor, 0)
        if self.rotary_header is not None:
            torch._dynamo.mark_static(self.rotary_header, 0)
        mrope_pos = getattr(self.forward_batch, "mrope_positions", None)
        if isinstance(mrope_pos, torch.Tensor) and mrope_pos.ndim == 2:
            torch._dynamo.mark_dynamic(mrope_pos, 1)

    def _forward(self, q, k, v, layer, forward_batch, save_kv_cache, kwargs):
        if self.metadata is None or forward_batch is not self.forward_batch:
            raise RuntimeError("GaudiRT attention metadata is not initialized for this batch")
        if not save_kv_cache or kwargs or k is None or v is None:
            raise ValueError("GaudiRT attention requires Q/K/V and KV writes")
        if (layer.attn_type != AttentionType.DECODER or layer.is_cross_attention or
                layer.qk_head_dim != layer.v_head_dim or layer.k_scale is not None or
                layer.v_scale is not None):
            raise ValueError("GaudiRT attention supports unquantized causal decoder attention only")
        softcap = float(layer.logit_cap or 0.0)
        sliding_window = _inclusive_sliding_window(layer.sliding_window_size)
        plan = self.attention_plan
        if sliding_window > 0:
            if sliding_window in self.swa_attention_plans:
                plan = self.swa_attention_plans[sliding_window]
            elif self.swa_attention_plan is not None and self.swa_window == sliding_window:
                plan = self.swa_attention_plan
            elif hasattr(self.metadata, "attention_plan_for"):
                plan = self.metadata.attention_plan_for(
                    self.query_heads, self.kv_backing_pool.head_num, layer.qk_head_dim, sliding_window
                )
        rows = q.shape[0]
        def _to_2d(t):
            if t.ndim == 2:
                return t
            return t.contiguous().reshape(rows, -1)

        k_buf, v_buf = self._kv_buffers_for_layer(layer.layer_id)
        return torch.ops.gaudirt._paged_attn_validated.default(
            _to_2d(q),
            _to_2d(k),
            _to_2d(v),
            k_buf,
            v_buf,
            self.row_locations, self.row_requests, self.rotary_positions, plan,
            self.rotary_header, layer.qk_head_dim, layer.scaling, softcap, sliding_window,
        )

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)


_GAUDIRT_QSA_DENSE_META = object()
_QSA_INDEXER_OOT_REGISTERED = False


def register_qsa_indexer_oot():
    """Register official OOT forward on QSAIndexer for dense seq_len <= indexer_budget."""
    global _QSA_INDEXER_OOT_REGISTERED
    if _QSA_INDEXER_OOT_REGISTERED:
        return
    try:
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
    except ImportError:
        return

    def _qsa_indexer_forward_oot(
        self,
        hidden_states,
        positions,
        forward_batch,
        indexer_metadata,
        cp_global_rope_positions=None,
    ):
        del hidden_states, positions, forward_batch, cp_global_rope_positions
        if indexer_metadata is _GAUDIRT_QSA_DENSE_META:
            return None
        raise NotImplementedError(
            "GaudiRT QSAIndexer requires GaudiRTQSAAttnBackend dense fast-path (seq_len <= indexer_budget)"
        )

    from sglang.kernels.fused_op import BaseFusedOp

    BaseFusedOp.register_oot_forward(QSAIndexer, _qsa_indexer_forward_oot, "gaudirt")
    _QSA_INDEXER_OOT_REGISTERED = True


class GaudiRTQSAAttnBackend(GaudiRTPagedAttnBackend):
    """QSA-aware paged attention backend on GaudiRT.

    When max sequence length <= indexer_budget, QSA mathematically selects all
    causal tokens 0..pos (all complete blocks + partial tail), which is bit-exact
    identical to dense causal paged attention. Longer contexts fail fast until
    device-side sparse QSA gather is wired.
    """

    def __init__(self, model_runner):
        super().__init__(model_runner)
        model_config = getattr(model_runner, "model_config", None)
        hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
        self.indexer_budget = int(getattr(hf_cfg, "indexer_budget", 2048))

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_extend():
            prefixes = forward_batch.extend_prefix_lens_cpu
            lengths = forward_batch.extend_seq_lens_cpu
            if isinstance(prefixes, torch.Tensor):
                prefixes = prefixes.tolist()
            if isinstance(lengths, torch.Tensor):
                lengths = lengths.tolist()
            max_seq = max((int(p) + int(l) for p, l in zip(prefixes, lengths)), default=0)
        elif forward_batch.forward_mode.is_decode():
            max_seq = max((int(x) for x in forward_batch.seq_lens_cpu.tolist()), default=0)
        else:
            max_seq = 0
        if max_seq > self.indexer_budget:
            raise NotImplementedError(
                f"GaudiRT QSA: sequence length {max_seq} exceeds indexer_budget={self.indexer_budget}; "
                "long-context sparse QSA gather is not yet wired"
            )
        super().init_forward_metadata(forward_batch)

    def get_indexer_metadata(self, layer_id, forward_batch):
        del layer_id, forward_batch
        return _GAUDIRT_QSA_DENSE_META

    def _forward_qsa(self, q, k, v, layer, forward_batch, save_kv_cache, kwargs):
        topk_indices = kwargs.pop("topk_indices", None)
        if topk_indices is not None:
            raise NotImplementedError(
                "GaudiRT QSA: sparse topk_indices attention is not yet wired for seq_len > indexer_budget"
            )
        return self._forward(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_qsa(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_qsa(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_qsa(q, k, v, layer, forward_batch, save_kv_cache, kwargs)


_DSA_INDEXER_OOT_REGISTERED = False
_MLA_BACKEND_HANDLER_REGISTERED = False


def register_dsa_indexer_oot():
    """Register official OOT forward on DSA Indexer / IndexerKPool for dense seq_len <= index_topk."""
    global _DSA_INDEXER_OOT_REGISTERED
    if _DSA_INDEXER_OOT_REGISTERED:
        return
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool

    def _dsa_indexer_forward_oot(
        self,
        x,
        q_lora,
        positions,
        forward_batch,
        layer_id,
        return_indices=True,
        return_indices_for_mha=False,
        **kwargs,
    ):
        del x, q_lora, positions, forward_batch, layer_id, kwargs
        if return_indices or return_indices_for_mha:
            raise NotImplementedError(
                "GaudiRT DSA Indexer only supports dense MHA path (seq_len <= index_topk, return_indices=False)"
            )
        return None

    from sglang.kernels.fused_op import BaseFusedOp

    BaseFusedOp.register_oot_forward(Indexer, _dsa_indexer_forward_oot, "gaudirt")
    BaseFusedOp.register_oot_forward(IndexerKPool, _dsa_indexer_forward_oot, "gaudirt")
    _DSA_INDEXER_OOT_REGISTERED = True


def register_mla_backend_handler():
    """Route DeepseekV2AttentionMLA through MHA prepare/core on GaudiRT."""
    global _MLA_BACKEND_HANDLER_REGISTERED
    if _MLA_BACKEND_HANDLER_REGISTERED:
        return
    try:
        from sglang.srt.models.deepseek_common.attention_backend_handler import (
            AttentionBackendRegistry,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
            AttnForwardMethod,
        )
    except ImportError:
        return

    AttentionBackendRegistry.register("gaudirt", lambda attn, fb: AttnForwardMethod.MHA)
    _MLA_BACKEND_HANDLER_REGISTERED = True


class GaudiRTMLAAttnBackend(GaudiRTPagedAttnBackend):
    """MLA / DSA-MLA paged attention backend via expanded MHA K/V on GaudiRT."""

    def __init__(self, model_runner):
        super().__init__(model_runner)
        model_config = getattr(model_runner, "model_config", None)
        hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
        self.dsa_index_topk = int(getattr(hf_cfg, "index_topk", 0) or 0)

    def init_forward_metadata(self, forward_batch):
        if self.dsa_index_topk > 0:
            if forward_batch.forward_mode.is_extend():
                prefixes = forward_batch.extend_prefix_lens_cpu
                lengths = forward_batch.extend_seq_lens_cpu
                if isinstance(prefixes, torch.Tensor):
                    prefixes = prefixes.tolist()
                if isinstance(lengths, torch.Tensor):
                    lengths = lengths.tolist()
                max_seq = max((int(p) + int(l) for p, l in zip(prefixes, lengths)), default=0)
            elif forward_batch.forward_mode.is_decode():
                max_seq = max((int(x) for x in forward_batch.seq_lens_cpu.tolist()), default=0)
            else:
                max_seq = 0
            if max_seq > self.dsa_index_topk:
                raise NotImplementedError(
                    f"GaudiRT DSA-MLA: sequence length {max_seq} exceeds index_topk={self.dsa_index_topk}; "
                    "long-context sparse DSA gather is not yet wired"
                )
        super().init_forward_metadata(forward_batch)

    def prepare_prefill_qkv(self, q, q_pe, kv_a, k_pe, positions, layer, forward_batch):
        del forward_batch
        if layer.qk_rope_head_dim > 0:
            if layer.rotary_emb is not None:
                q_pe, k_pe = layer.rotary_emb(positions, q_pe, k_pe)
            q_nope = q[..., : layer.qk_nope_head_dim]
            q = torch.cat([q_nope, q_pe], dim=-1)
        kv = layer.kv_b_proj(kv_a)[0]
        kv = kv.view(-1, layer.num_local_heads, layer.qk_nope_head_dim + layer.v_head_dim)
        k_nope, v = kv.split([layer.qk_nope_head_dim, layer.v_head_dim], dim=-1)
        if layer.qk_rope_head_dim > 0:
            k_rope = k_pe.expand(-1, layer.num_local_heads, -1)
            k = torch.cat([k_nope, k_rope], dim=-1)
        else:
            k = k_nope
        return q, k, v

    def _forward_mla(self, q, k, v, layer, forward_batch, save_kv_cache, kwargs):
        del save_kv_cache
        key_value_num_tokens = kwargs.pop("key_value_num_tokens", None)
        if key_value_num_tokens is not None:
            raise NotImplementedError("GaudiRT MLA-MHA does not support split key_value_num_tokens")
        return self._forward(q, k, v, layer, forward_batch, True, kwargs)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_mla(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_mla(q, k, v, layer, forward_batch, save_kv_cache, kwargs)

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_mla(q, k, v, layer, forward_batch, save_kv_cache, kwargs)


_ATTENTION_REGISTERED = False


def register_attention() -> None:
    """Register the 'gaudirt' attention backend via SGLang 1.0's official registry."""
    global _ATTENTION_REGISTERED
    if _ATTENTION_REGISTERED:
        return

    from sglang.srt.layers.attention.attention_registry import register_attention_backend

    register_qsa_indexer_oot()
    register_dsa_indexer_oot()
    register_mla_backend_handler()

    @register_attention_backend("gaudirt")
    def create_gaudirt_backend(runner):
        from .compressed_attn import GaudiRTCompressedAttnBackend, GaudiRTCompressedKVPool

        if isinstance(getattr(runner, "token_to_kv_pool", None), GaudiRTCompressedKVPool):
            return GaudiRTCompressedAttnBackend(runner)
        if getattr(runner, "use_mla_backend", False):
            return GaudiRTMLAAttnBackend(runner)
        try:
            from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

            if is_qwen_qsa(runner.model_config):
                return GaudiRTQSAAttnBackend(runner)
        except ImportError:
            pass
        return GaudiRTPagedAttnBackend(runner)

    _ATTENTION_REGISTERED = True
