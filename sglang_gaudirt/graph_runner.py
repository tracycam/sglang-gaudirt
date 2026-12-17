# SPDX-License-Identifier: Apache-2.0
"""Single-graph Gaudi2 decode runner built directly on SGLang's `DecodeCudaGraphRunner`."""

from __future__ import annotations

from functools import cache

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

logger = logging.getLogger(__name__)


class GaudiFullGraphBackend(BaseGraphBackend):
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
        self._graph_pool = torch.gaudi.graph_pool_handle()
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
        import time
        from torch_gaudirt.compile import get_compile_stats

        t0 = time.perf_counter()
        st_before = get_compile_stats()

        # Two eager warmups compile all TPC/MME kernels & warm lazy caches before capture.
        for _ in range(2):
            torch.gaudi.synchronize(self._device_idx)
            self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()

        torch.gaudi.synchronize(self._device_idx)
        self._tp_group.barrier()

        with torch.gaudi.graph(self._device_idx, pool=self._graph_pool) as g:
            out = forward_fn()

        self._graphs[shape_key] = g
        self._outputs[shape_key] = out
        if capture_inputs is not None:
            self._capture_inputs[shape_key] = capture_inputs

        if getattr(self._tp_group, "rank_in_group", 0) == 0:
            st_after = get_compile_stats()
            delta = {k: st_after[k] - st_before.get(k, 0) for k in st_after}
            gs = g.stats
            logger.info(
                "[GaudiGraphCapture] key=%s elapsed=%.3fs mme=%d tpc=%d edma=%d compile_delta=%s",
                shape_key,
                time.perf_counter() - t0,
                gs.num_mme_ops,
                gs.num_tpc_ops,
                gs.num_edma_ops,
                delta,
            )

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
        # Enforce zero host-blocking device syncs on every production graph replay.
        with torch.gaudi.forbid_sync():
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


def _backend_can_run_graph(backend, batch: "ForwardBatch", extra: int = 0) -> bool:
    check = getattr(backend, "can_run_graph_batch", None)
    return True if check is None else bool(check(batch, extra))


class GaudiGraphRunner(DecodeCudaGraphRunner):
    """Thin subclass of upstream `DecodeCudaGraphRunner` for single-graph Gaudi2 decode."""

    def capture(self) -> None:
        super().capture()
        from sglang.srt.utils.gc_utils import freeze_gc
        from torch_gaudirt.compile import get_compile_stats

        logger.info("[GaudiCompileStats] total=%s", get_compile_stats())
        freeze_gc("GaudiGraphRunner")

    def can_run_graph(self, forward_batch: "ForwardBatch") -> bool:
        if not super().can_run_graph(forward_batch):
            return False

        extra = 0
        if forward_batch.forward_mode.is_target_verify() and forward_batch.spec_info is not None:
            extra = int(getattr(forward_batch.spec_info, "draft_token_num", 0) or 0)
        return _backend_can_run_graph(self.attn_backend, forward_batch, extra)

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


@cache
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
            return _backend_can_run_graph(
                self.draft_attn_backend, forward_batch, int(self.speculative_num_steps)
            )

    class GaudiDraftExtendGraphRunner(EAGLEDraftExtendCudaGraphRunner):
        """Single-graph Gaudi2 EAGLE/MTP/STANDALONE draft-extend runner."""

        def can_run_graph(self, forward_batch: "ForwardBatch") -> bool:
            if not super().can_run_graph(forward_batch):
                return False
            return _backend_can_run_graph(self.draft_extend_attn_backend, forward_batch)

    return GaudiDraftGraphRunner, GaudiDraftExtendGraphRunner
