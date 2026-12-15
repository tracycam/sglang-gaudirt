# SPDX-License-Identifier: Apache-2.0
"""`GaudiCommunicator` — native Gaudi2 device communicator (peer to `PyNcclCommunicator`).

Wraps `ProcessGroupGaudi`'s underlying `grt_comm_t*` directly (zero duplicate QPs,
zero extra `scaleout_send` ARC streams, zero OOB handshakes) and routes `all_gatherv`,
`reduce_scatterv`, and `all_to_all_single` to GaudiRT's descriptor-driven variable-length
RDMA primitives with zero `max(sizes)` padding.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, List, Optional, Sequence, Tuple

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


class _GaudiAsyncCommHandle:
    """Hardware Long-SO join token for Fork-Join overlapped collectives.

    Safe in both Eager mode and single-graph `torch.gaudi.graph` capture:
    `wait()` orders the Compute stream after the logical Comm stream with zero
    host synchronization and releases temporary buffer keepalives.
    """

    __slots__ = ("_event", "_keepalive", "_on_join", "_waited")

    def __init__(
        self,
        event: Any = None,
        *,
        keepalive: Tuple[Any, ...] = (),
        on_join: Optional[Callable[[], None]] = None,
    ) -> None:
        self._event = event
        self._keepalive = keepalive
        self._on_join = on_join
        self._waited = False

    def wait(self) -> None:
        if self._waited:
            return
        self._waited = True
        try:
            if self._event is not None:
                torch.gaudi.wait_event(self._event)
            if self._on_join is not None:
                self._on_join()
        finally:
            self._event = None
            self._keepalive = ()
            self._on_join = None


class GaudiCommunicator:
    """Platform-native Gaudi2 device communicator plugged into SGLang `GroupCoordinator`."""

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
        # Capability flags inspected by SGLang DP/TBO/MoE transport seams.
        self.supports_native_gatherv: bool = self.available
        self.supports_native_reduce_scatter: bool = self.available
        self.supports_async_fork_join: bool = (
            self.available
            and hasattr(self._backend, "record_event")
            and hasattr(self._backend, "wait_event")
        )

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
        # GaudiRT variable-length collectives execute as a single autonomous hardware round.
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
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        if (
            self._backend is not None
            and t.dtype == torch.bfloat16
            and op == ReduceOp.SUM
            and hasattr(self._backend, "all_reduce_bf16")
        ):
            self._backend.all_reduce_bf16(t, None, False)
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
        inp = in_tensor if in_tensor.is_contiguous() else in_tensor.contiguous()
        if (
            self._backend is not None
            and inp.dtype == torch.bfloat16
            and op == ReduceOp.SUM
            and out_tensor.is_contiguous()
            and hasattr(self._backend, "all_reduce_bf16")
        ):
            self._backend.all_reduce_bf16(inp, out_tensor, False)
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
        assert self._backend is not None, "GaudiCommunicator is unavailable"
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
        self._backend.all_gather_v(inp, out, elem_counts, False, None)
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
        assert self._backend is not None, "GaudiCommunicator is unavailable"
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
        self._backend.reduce_scatter_v(inp, out, elem_counts, op_name, False, None)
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
        assert self._backend is not None, "GaudiCommunicator is unavailable"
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
        self._backend.all_to_all_v(inp, out, send_counts, recv_counts, False, None)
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

    # ── Native Gaudi2 Fork-Join Single-Graph Overlap Surface (B2.2) ──────────

    def record_event(self):
        """Record a completion/capture event on this group's logical Comm stream."""
        assert self._backend is not None, "GaudiCommunicator is unavailable"
        from torch_gaudirt.comm import GaudiEvent

        return GaudiEvent(int(self._backend.record_event()))

    def wait_event(self, event: Any) -> None:
        """Order this group's logical Comm stream after `event` (Fork edge in Eager & Graph)."""
        assert self._backend is not None, "GaudiCommunicator is unavailable"
        self._backend.wait_event(event._require_handle())

    def all_reduce_bf16(
        self,
        send: torch.Tensor,
        recv: Optional[torch.Tensor] = None,
        *,
        on_comm_stream: bool = False,
    ) -> torch.Tensor:
        assert self._backend is not None, "GaudiCommunicator is unavailable"
        return self._backend.all_reduce_bf16(send, recv, bool(on_comm_stream))

    def all_gather_v(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        counts: Sequence[int],
        *,
        on_comm_stream: bool = False,
        slice_slot: Any = None,
    ) -> torch.Tensor:
        assert self._backend is not None, "GaudiCommunicator is unavailable"
        raw_slot = (
            slice_slot._raw
            if slice_slot is not None and hasattr(slice_slot, "_raw")
            else slice_slot
        )
        return self._backend.all_gather_v(
            send, recv, [int(v) for v in counts], bool(on_comm_stream), raw_slot
        )

    def reduce_scatter_v(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        recv_counts: Sequence[int],
        *,
        reduce_op: str = "sum",
        on_comm_stream: bool = False,
        slice_slot: Any = None,
    ) -> torch.Tensor:
        assert self._backend is not None, "GaudiCommunicator is unavailable"
        raw_slot = (
            slice_slot._raw
            if slice_slot is not None and hasattr(slice_slot, "_raw")
            else slice_slot
        )
        return self._backend.reduce_scatter_v(
            send,
            recv,
            [int(v) for v in recv_counts],
            str(reduce_op),
            bool(on_comm_stream),
            raw_slot,
        )

    def all_to_all_v(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
        *,
        on_comm_stream: bool = False,
        slice_slot: Any = None,
    ) -> torch.Tensor:
        assert self._backend is not None, "GaudiCommunicator is unavailable"
        raw_slot = (
            slice_slot._raw
            if slice_slot is not None and hasattr(slice_slot, "_raw")
            else slice_slot
        )
        return self._backend.all_to_all_v(
            send,
            recv,
            [int(v) for v in send_counts],
            [int(v) for v in recv_counts],
            bool(on_comm_stream),
            raw_slot,
        )

    def all_gather_async(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: Optional[List[int]] = None,
    ) -> _GaudiAsyncCommHandle:
        """Fork peer `all_gather_v` onto `comm.stream()` (Eager & single-graph safe).

        Copies this rank's local self-slice on the Compute stream before the
        Compute->Comm Fork event so peer RDMA transfers can overlap concurrently
        with independent Compute work until `.wait()` joins via hardware Long-SO.
        """
        if not self.available or self.world_size <= 1:
            if input_tensor.numel() > 0 and output_tensor.data_ptr() != input_tensor.data_ptr():
                output_tensor.view(-1).narrow(0, 0, input_tensor.numel()).copy_(
                    input_tensor.view(-1)
                )
            return _GaudiAsyncCommHandle()

        assert self._backend is not None
        inp = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        out = output_tensor if output_tensor.is_contiguous() else output_tensor.contiguous()
        if sizes is not None:
            row_elems = _row_elems(out)
            elem_counts = [int(s) * row_elems for s in sizes]
        else:
            n = int(inp.numel())
            if n == 0:
                return _GaudiAsyncCommHandle()
            elem_counts = [n] * self.world_size

        self_elems = elem_counts[self.rank]
        self_elem_off = sum(elem_counts[: self.rank])
        if self_elems > 0:
            self_dst_va = out.data_ptr() + self_elem_off * out.element_size()
            if inp.data_ptr() != self_dst_va:
                out.view(-1).narrow(0, self_elem_off, self_elems).copy_(
                    inp.view(-1).narrow(0, 0, self_elems)
                )

        ev_fork = torch.gaudi.record_event()
        self.wait_event(ev_fork)
        self._backend.all_gather_v(inp, out, elem_counts, True, None)
        ev_join = self.record_event()

        on_join = (
            (lambda: output_tensor.copy_(out)) if out is not output_tensor else None
        )
        return _GaudiAsyncCommHandle(
            ev_join,
            keepalive=(inp, out, input_tensor, output_tensor),
            on_join=on_join,
        )

    def reduce_scatter_async(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        sizes: Optional[List[int]] = None,
    ) -> _GaudiAsyncCommHandle:
        """Fork 1-phase In-NIC BF16 `reduce_scatter_v` onto `comm.stream()`."""
        if not self.available or self.world_size <= 1:
            if output_tensor.numel() > 0 and output_tensor.data_ptr() != input_tensor.data_ptr():
                output_tensor.view(-1).copy_(
                    input_tensor.view(-1).narrow(0, 0, output_tensor.numel())
                )
            return _GaudiAsyncCommHandle()

        if input_tensor.dtype != torch.bfloat16 or op != ReduceOp.SUM:
            with self.change_state(enable=True):
                self.reduce_scatter(output_tensor, input_tensor, op=op, sizes=sizes)
            return _GaudiAsyncCommHandle()

        assert self._backend is not None
        inp = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        out = output_tensor if output_tensor.is_contiguous() else output_tensor.contiguous()
        if sizes is not None:
            row_elems = _row_elems(inp)
            elem_counts = [int(s) * row_elems for s in sizes]
        else:
            n = int(out.numel())
            if n == 0:
                return _GaudiAsyncCommHandle()
            elem_counts = [n] * self.world_size

        self_elems = elem_counts[self.rank]
        self_elem_off = sum(elem_counts[: self.rank])
        if self_elems > 0:
            self_src_va = inp.data_ptr() + self_elem_off * inp.element_size()
            if out.data_ptr() != self_src_va:
                out.view(-1).narrow(0, 0, self_elems).copy_(
                    inp.view(-1).narrow(0, self_elem_off, self_elems)
                )

        ev_fork = torch.gaudi.record_event()
        self.wait_event(ev_fork)
        self._backend.reduce_scatter_v(inp, out, elem_counts, "sum", True, None)
        ev_join = self.record_event()

        on_join = (
            (lambda: output_tensor.copy_(out)) if out is not output_tensor else None
        )
        return _GaudiAsyncCommHandle(
            ev_join,
            keepalive=(inp, out, input_tensor, output_tensor),
            on_join=on_join,
        )

    def all_reduce_async(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
    ) -> _GaudiAsyncCommHandle:
        """Fork in-place BF16 SUM `all_reduce` onto `comm.stream()` (Eager & single-graph safe)."""
        if not self.available or self.world_size <= 1 or tensor.numel() == 0:
            return _GaudiAsyncCommHandle()

        if (
            self._backend is not None
            and tensor.dtype == torch.bfloat16
            and op == ReduceOp.SUM
            and tensor.is_contiguous()
            and int(tensor.numel()) >= self.world_size
            and hasattr(self._backend, "all_reduce_bf16")
        ):
            ev_fork = torch.gaudi.record_event()
            self.wait_event(ev_fork)
            self._backend.all_reduce_bf16(tensor, None, True)
            ev_join = self.record_event()
            return _GaudiAsyncCommHandle(ev_join, keepalive=(tensor,))

        with self.change_state(enable=True):
            self.all_reduce(tensor, op=op)
        return _GaudiAsyncCommHandle()
