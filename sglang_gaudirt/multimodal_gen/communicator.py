"""GaudiRT device communicator for sglang.multimodal_gen."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from sglang.multimodal_gen.runtime.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from sglang.multimodal_gen.runtime.distributed.utils import (
    all_gather_single,
    reduce_scatter_single,
)


class GaudiRTDeviceCommunicator(DeviceCommunicatorBase):
    """Device communicator backed by GaudiRT's HCCL ProcessGroup."""

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
    ):
        super().__init__(cpu_group, device, device_group, unique_name)

    def all_reduce(
        self,
        input_: torch.Tensor,
        op: ReduceOp | None = ReduceOp.SUM,
    ) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        out = input_.contiguous()
        dist.all_reduce(out, op=op or ReduceOp.SUM, group=self.device_group)
        return out

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        if dim < 0:
            dim += input_.dim()
        input_ = input_.contiguous()
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        all_gather_single(output_tensor, input_, group=self.device_group)
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def reduce_scatter(
        self,
        input_: torch.Tensor,
        dim: int = -1,
        op: ReduceOp = ReduceOp.SUM,
    ) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        if dim < 0:
            dim += input_.dim()
        input_ = input_.contiguous()
        input_size = list(input_.size())
        if input_size[dim] % self.world_size != 0:
            raise ValueError(
                f"GaudiRT reduce_scatter dim {dim} size {input_size[dim]} "
                f"must be divisible by world_size {self.world_size}"
            )
        chunk = input_size[dim] // self.world_size
        reshaped = input_.reshape(
            *input_size[:dim], self.world_size, chunk, *input_size[dim + 1 :]
        ).movedim(dim, 0).contiguous()
        out_shape = list(input_size)
        out_shape[dim] = chunk
        output = torch.empty(out_shape, dtype=input_.dtype, device=input_.device)
        reduce_scatter_single(output, reshaped, op=op, group=self.device_group)
        return output

    def all_to_all_4D(
        self,
        input_: torch.Tensor,
        scatter_dim: int = 2,
        gather_dim: int = 1,
    ) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        if input_.dim() != 4:
            raise ValueError(
                f"all_to_all_4D expects 4D tensor, got shape {tuple(input_.shape)}"
            )
        bs, d1, d2, d3 = input_.shape
        p = self.world_size
        if scatter_dim == 2 and gather_dim == 1:
            if d2 % p != 0:
                raise ValueError(
                    f"all_to_all_4D scatter_dim=2 size {d2} not divisible by {p}"
                )
            sub_h = d2 // p
            # [B, S/P, H, D] -> [P, S/P, B, H/P, D] -> all_to_all -> [B, S, H/P, D]
            send = (
                input_.reshape(bs, d1, p, sub_h, d3)
                .permute(2, 1, 0, 3, 4)
                .contiguous()
            )
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, group=self.device_group)
            return recv.reshape(p * d1, bs, sub_h, d3).transpose(0, 1).contiguous()
        if scatter_dim == 1 and gather_dim == 2:
            if d1 % p != 0:
                raise ValueError(
                    f"all_to_all_4D scatter_dim=1 size {d1} not divisible by {p}"
                )
            sub_s = d1 // p
            # [B, S, H/P, D] -> [P, H/P, S/P, B, D] -> all_to_all -> [B, S/P, H, D]
            send = (
                input_.reshape(bs, p, sub_s, d2, d3)
                .permute(1, 3, 2, 0, 4)
                .contiguous()
            )
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, group=self.device_group)
            return (
                recv.permute(3, 2, 0, 1, 4)
                .reshape(bs, sub_s, p * d2, d3)
                .contiguous()
            )
        raise ValueError(
            f"Unsupported all_to_all_4D dims: scatter_dim={scatter_dim}, gather_dim={gather_dim}"
        )
