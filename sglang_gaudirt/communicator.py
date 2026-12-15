# SPDX-License-Identifier: Apache-2.0
"""`GaudiCommunicator` — thin SGLang `GroupCoordinator` adapter over `ProcessGroupGaudi`.

All collective orchestration (local self-slice copies, hardware Compute<->Comm SOB
Fork/Join events, buffer keepalive, and `c10d::Work` completion semantics) lives in
`torch-gaudirt` / `GaudiRT`. This adapter only translates SGLang row-count group APIs
to `ProcessGroupGaudi` calls and fails fast on missing multi-rank backends.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, List, Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp


def _row_elems(tensor: torch.Tensor) -> int:
    if tensor.dim() <= 1:
        return 1
    prod = 1
    for d in tensor.shape[1:]:
        prod *= int(d)
    return prod


def _reduce_op_name(op: ReduceOp) -> str:
    if op == ReduceOp.SUM:
        return "sum"
    if op == ReduceOp.MIN:
        return "min"
    if op == ReduceOp.MAX:
        return "max"
    if op == ReduceOp.AVG:
        return "avg"
    if op == ReduceOp.PRODUCT:
        return "prod"
    raise ValueError(f"GaudiCommunicator: unsupported ReduceOp {op!r}")


class _CompletedSingleRankWork:
    """Minimal `c10d::Work`-compatible token returned ONLY for `world_size == 1`."""

    __slots__ = ()

    def is_completed(self) -> bool:
        return True

    def wait(self) -> bool:
        return True


class GaudiCommunicator:
    """Thin SGLang device communicator adapter delegating to `ProcessGroupGaudi`."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        *,
        group_name: Optional[str] = None,
    ) -> None:
        self.group = group
        self.device = torch.device(device)
        self.group_name = group_name
        self.world_size = int(dist.get_world_size(group))
        self.rank = int(dist.get_rank(group))
        self.disabled = True

        backend = None
        if self.world_size > 1 and hasattr(group, "_get_backend"):
            try:
                backend = group._get_backend(self.device)
            except Exception:
                backend = None
        self._backend: Optional[Any] = backend
        self.available: bool = (
            self.world_size > 1
            and self._backend is not None
            and hasattr(self._backend, "all_gather_v")
            and hasattr(self._backend, "reduce_scatter_v")
            and hasattr(self._backend, "all_to_all_v")
        )
        self.supports_native_gatherv: bool = self.available
        self.supports_native_reduce_scatter: bool = self.available
        self.supports_async_fork_join: bool = (
            self.available
            and hasattr(self._backend, "all_gather_v_async")
            and hasattr(self._backend, "reduce_scatter_v_async")
            and hasattr(self._backend, "all_reduce_async")
        )

    def _require_backend(self, op: str) -> Any:
        if not self.available or self._backend is None:
            raise RuntimeError(
                f"GaudiCommunicator.{op}: native Gaudi collective backend is unavailable "
                f"(group={self.group_name!r}, world_size={self.world_size})"
            )
        return self._backend

    @contextmanager
    def change_state(self, enable: Optional[bool] = None, stream: Any = None):
        if enable is None:
            enable = not self.disabled
        old_disabled = self.disabled
        self.disabled = not bool(enable)
        try:
            yield
        finally:
            self.disabled = old_disabled

    def group_start(self) -> None:
        pass

    def group_end(self) -> None:
        pass

    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
    ) -> Optional[torch.Tensor]:
        if self.disabled:
            return None
        if self.world_size <= 1 or tensor.numel() == 0:
            return tensor
        backend = self._require_backend("all_reduce")
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        if (
            t.dtype == torch.bfloat16
            and op == ReduceOp.SUM
            and hasattr(backend, "all_reduce_bf16")
        ):
            backend.all_reduce_bf16(t, None, False)
        else:
            dist.all_reduce(t, op=op, group=self.group)
        if t is not tensor:
            tensor.copy_(t)
        return tensor

    def outplace_all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: Optional[torch.Tensor] = None,
        op: ReduceOp = ReduceOp.SUM,
    ) -> Optional[torch.Tensor]:
        if self.disabled:
            return None
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)
        if self.world_size <= 1 or in_tensor.numel() == 0:
            if in_tensor.numel() > 0:
                out_tensor.copy_(in_tensor)
            return out_tensor
        backend = self._require_backend("outplace_all_reduce")
        inp = in_tensor if in_tensor.is_contiguous() else in_tensor.contiguous()
        if (
            inp.dtype == torch.bfloat16
            and op == ReduceOp.SUM
            and out_tensor.is_contiguous()
            and hasattr(backend, "all_reduce_bf16")
        ):
            backend.all_reduce_bf16(inp, out_tensor, False)
            return out_tensor
        out_tensor.copy_(inp)
        dist.all_reduce(out_tensor, op=op, group=self.group)
        return out_tensor

    def all_gather(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: Optional[List[int]] = None,
    ) -> None:
        if self.disabled or self.world_size <= 1:
            return
        backend = self._require_backend("all_gather")
        inp = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        out = output_tensor if output_tensor.is_contiguous() else output_tensor.contiguous()
        if sizes is not None:
            row_elems = _row_elems(out)
            elem_counts = [int(s) * row_elems for s in sizes]
        else:
            n = int(inp.numel())
            if n == 0:
                return
            elem_counts = [n] * self.world_size
        backend.all_gather_v(inp, out, elem_counts, False, None)
        if out is not output_tensor:
            output_tensor.copy_(out)

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        sizes: Optional[List[int]] = None,
    ) -> None:
        if self.disabled or self.world_size <= 1:
            return
        backend = self._require_backend("reduce_scatter")
        inp = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        out = output_tensor if output_tensor.is_contiguous() else output_tensor.contiguous()
        op_name = _reduce_op_name(op)
        if sizes is not None:
            row_elems = _row_elems(inp)
            elem_counts = [int(s) * row_elems for s in sizes]
        else:
            n = int(out.numel())
            if n == 0:
                return
            elem_counts = [n] * self.world_size
        backend.reduce_scatter_v(inp, out, elem_counts, op_name, False, None)
        if out is not output_tensor:
            output_tensor.copy_(out)

    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: Optional[Sequence[int]] = None,
        input_split_sizes: Optional[Sequence[int]] = None,
    ) -> None:
        if self.disabled or self.world_size <= 1:
            return
        backend = self._require_backend("all_to_all_single")
        inp = input if input.is_contiguous() else input.contiguous()
        out = output if output.is_contiguous() else output.contiguous()
        row_elems = _row_elems(inp)
        if input_split_sizes is None:
            send_counts = [int(inp.numel() // self.world_size)] * self.world_size
        else:
            send_counts = [int(s) * row_elems for s in input_split_sizes]
        if output_split_sizes is None:
            recv_counts = [int(out.numel() // self.world_size)] * self.world_size
        else:
            recv_counts = [int(s) * row_elems for s in output_split_sizes]
        backend.all_to_all_v(inp, out, send_counts, recv_counts, False, None)
        if out is not output:
            output.copy_(out)

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> Optional[torch.Tensor]:
        if self.disabled:
            return None
        if self.world_size <= 1 or tensor.numel() == 0:
            return tensor
        global_src = dist.get_global_rank(self.group, int(src))
        dist.broadcast(tensor, src=global_src, group=self.group)
        return tensor

    def all_gather_async(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: Optional[List[int]] = None,
    ) -> Any:
        """Delegate async Fork-Join `all_gather_v` directly to `ProcessGroupGaudi` -> `c10d::Work`."""
        if self.world_size <= 1:
            if input_tensor.numel() > 0 and output_tensor.data_ptr() != input_tensor.data_ptr():
                output_tensor.view(-1).narrow(0, 0, input_tensor.numel()).copy_(
                    input_tensor.view(-1)
                )
            return _CompletedSingleRankWork()
        backend = self._require_backend("all_gather_async")
        if sizes is not None:
            row_elems = _row_elems(output_tensor)
            elem_counts = [int(s) * row_elems for s in sizes]
        else:
            n = int(input_tensor.numel())
            if n == 0:
                return _CompletedSingleRankWork()
            elem_counts = [n] * self.world_size
        return backend.all_gather_v_async(output_tensor, input_tensor, elem_counts, None)

    def reduce_scatter_async(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        sizes: Optional[List[int]] = None,
    ) -> Any:
        """Delegate async Fork-Join `reduce_scatter_v` directly to `ProcessGroupGaudi` -> `c10d::Work`."""
        if self.world_size <= 1:
            if output_tensor.numel() > 0 and output_tensor.data_ptr() != input_tensor.data_ptr():
                output_tensor.view(-1).copy_(
                    input_tensor.view(-1).narrow(0, 0, output_tensor.numel())
                )
            return _CompletedSingleRankWork()
        backend = self._require_backend("reduce_scatter_async")
        if sizes is not None:
            row_elems = _row_elems(input_tensor)
            elem_counts = [int(s) * row_elems for s in sizes]
        else:
            n = int(output_tensor.numel())
            if n == 0:
                return _CompletedSingleRankWork()
            elem_counts = [n] * self.world_size
        return backend.reduce_scatter_v_async(
            output_tensor, input_tensor, elem_counts, _reduce_op_name(op), None
        )

    def all_reduce_async(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
    ) -> Any:
        """Delegate async Fork-Join `all_reduce` directly to `ProcessGroupGaudi` -> `c10d::Work`."""
        if self.world_size <= 1 or tensor.numel() == 0:
            return _CompletedSingleRankWork()
        backend = self._require_backend("all_reduce_async")
        return backend.all_reduce_async(tensor, _reduce_op_name(op))
