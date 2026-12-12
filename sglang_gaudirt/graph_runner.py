# SPDX-License-Identifier: Apache-2.0
"""Single-graph Gaudi2 decode runner built directly on SGLang's `DecodeCudaGraphRunner`."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend.base_cuda_graph_backend import (
    BaseCudaGraphBackend,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

logger = logging.getLogger(__name__)


class GaudiFullGraphBackend(BaseCudaGraphBackend):
    """Captures the ENTIRE decode forward (including TP collectives) into ONE `torch.gaudi.graph` per shape."""

    def __init__(
        self,
        cuda_graph_runner: "BaseCudaGraphRunner",
        *,
        enable_memory_saver: bool = False,
        reuse_output_buffer: bool = False,
        **_kwargs: Any,
    ) -> None:
        self._graphs: Dict[Any, Any] = {}
        self._outputs: Dict[Any, Any] = {}
        self._capture_inputs: Dict[Any, Any] = {}
        self._device_idx = int(torch.gaudi.current_device())
        self._tp_group = getattr(cuda_graph_runner.model_runner, "tp_group", None)
        if self._tp_group is None:
            from sglang.srt.runtime_context import get_parallel

            self._tp_group = get_parallel().tp_group

    @contextmanager
    def capture_session(self, stream: Any):
        # Gaudi2 uses a single shared native Compute Stream per device (no CUDA mem pool handle needed).
        yield

    def capture_one(
        self,
        shape_key: "ShapeKey",
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        # Two eager warmups compile all TPC/MME kernels & warm lazy caches before capture.
        for _ in range(2):
            torch.gaudi.synchronize(self._device_idx)
            self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()

        torch.gaudi.synchronize(self._device_idx)
        self._tp_group.barrier()

        with torch.gaudi.graph(self._device_idx) as g:
            out = forward_fn()

        self._graphs[shape_key] = g
        self._outputs[shape_key] = out
        if capture_inputs is not None:
            self._capture_inputs[shape_key] = capture_inputs

    def can_run(self, forward_batch: "ForwardBatch", shape_key: "ShapeKey") -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        yield

    def replay(
        self,
        shape_key: "ShapeKey",
        static_forward_batch: "ForwardBatch",
        **kwargs,
    ) -> Any:
        self._graphs[shape_key].replay()
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        for g in self._graphs.values():
            try:
                g.close()
            except Exception:
                pass
        self._graphs.clear()
        self._outputs.clear()
        self._capture_inputs.clear()


class GaudiGraphRunner(DecodeCudaGraphRunner):
    """Thin subclass of upstream `DecodeCudaGraphRunner` with Gaudi2 KV bucket admission."""

    def can_run_graph(self, forward_batch: "ForwardBatch") -> bool:
        if not super().can_run_graph(forward_batch):
            return False

        # Ensure every active sequence fits within the captured KV bucket length;
        # longer sequences gracefully fall back to eager `forward_decode` / `forward_extend`.
        bucket_limit = getattr(self.attn_backend, "graph_kv_bucket_len", None)
        if bucket_limit is not None:
            extra = 0
            if (
                forward_batch.forward_mode.is_target_verify()
                and forward_batch.spec_info is not None
            ):
                extra = int(getattr(forward_batch.spec_info, "draft_token_num", 0) or 0)
            seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_cpu is not None and seq_cpu.numel() > 0:
                if int(seq_cpu.max().item()) + extra > int(bucket_limit):
                    return False
            else:
                seq_dev = getattr(forward_batch, "seq_lens", None)
                max_ctx = getattr(self.attn_backend, "max_context_len", None)
                if (
                    seq_dev is not None
                    and seq_dev.numel() > 0
                    and (max_ctx is None or int(bucket_limit) < int(max_ctx))
                ):
                    if int(seq_dev.max().item()) + extra > int(bucket_limit):
                        return False
        return True

    def execute(
        self,
        forward_batch: "ForwardBatch",
        pp_proxy_tensors: Optional[Any] = None,
    ) -> Any:
        out = super().execute(forward_batch, pp_proxy_tensors)
        if forward_batch.forward_mode.is_decode():
            track_fn = getattr(
                self.attn_backend, "track_decode_states_after_graph", None
            )
            if track_fn is not None:
                track_fn(forward_batch)
        return out


def _make_gaudi_draft_graph_runners():
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
        EAGLEDraftExtendCudaGraphRunner,
    )

    class GaudiDraftGraphRunner(EAGLEDraftCudaGraphRunner):
        """Single-graph Gaudi2 EAGLE/MTP/STANDALONE multi-step draft runner."""

        def can_run_graph(self, forward_batch: "ForwardBatch") -> bool:
            if not super().can_run_graph(forward_batch):
                return False
            bucket_limit = getattr(self.draft_attn_backend, "graph_kv_bucket_len", None)
            if bucket_limit is not None:
                seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
                if seq_cpu is not None and seq_cpu.numel() > 0:
                    if (
                        int(seq_cpu.max().item()) + int(self.speculative_num_steps)
                        > int(bucket_limit)
                    ):
                        return False
            return True

    class GaudiDraftExtendGraphRunner(EAGLEDraftExtendCudaGraphRunner):
        """Single-graph Gaudi2 EAGLE/MTP/STANDALONE draft-extend runner."""

        def can_run_graph(self, forward_batch: "ForwardBatch") -> bool:
            if not super().can_run_graph(forward_batch):
                return False
            bucket_limit = getattr(
                self.draft_extend_attn_backend, "graph_kv_bucket_len", None
            )
            if bucket_limit is not None:
                seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
                if seq_cpu is not None and seq_cpu.numel() > 0:
                    if int(seq_cpu.max().item()) > int(bucket_limit):
                        return False
            return True

    return GaudiDraftGraphRunner, GaudiDraftExtendGraphRunner
