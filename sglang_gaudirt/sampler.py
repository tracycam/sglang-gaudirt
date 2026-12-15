# SPDX-License-Identifier: Apache-2.0
"""Official Gaudi2 custom Sampler backend registered via `register_sampler_backend`."""

from __future__ import annotations

import logging
from typing import List

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import (
    SGLANG_RETURN_ORIGINAL_LOGPROB,
    Sampler,
    register_sampler_backend,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

logger = logging.getLogger(__name__)

_SAMPLER_REGISTERED = False


class GaudiSampler(Sampler):
    """Zero-Triton Gaudi2 Sampler backed by `torch.argmax` & `torch.ops.gaudi.sample_vocab_out`."""

    def __init__(self) -> None:
        super().__init__()
        self._rng_counter: int = 0x517CC1B7

    def _next_seeds(self, batch_size: int, device: torch.device) -> torch.Tensor:
        self._rng_counter = (self._rng_counter + 0x9E3779B9) & 0x7FFFFFFF
        base = self._rng_counter
        s0 = [((base + i * 2654435761) & 0x7FFFFFFF) for i in range(batch_size)]
        s1 = [
            (((base ^ 0x243F6A88) + i * 1597334677) & 0x7FFFFFFF)
            for i in range(batch_size)
        ]
        return torch.tensor(
            list(zip(s0, s1)), dtype=torch.int32, device=device
        ).contiguous()

    def forward(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        return_logprob: bool,
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        logits = logits_output.next_token_logits
        logits = self._preprocess_logits(logits, sampling_info)

        needs_full_logprobs = bool(
            return_logprob
            and (
                any(x > 0 for x in top_logprobs_nums)
                or any(x is not None for x in token_ids_logprobs)
            )
        )
        use_scalar_logprob = bool(return_logprob and not needs_full_logprobs)

        original_logprobs = None
        logprobs = None
        if needs_full_logprobs and (
            sampling_info.is_all_greedy or SGLANG_RETURN_ORIGINAL_LOGPROB
        ):
            original_logprobs = logprobs = torch.nn.functional.log_softmax(
                logits, dim=-1
            )

        if sampling_info.is_all_greedy and not use_scalar_logprob:
            batch_next_token_ids = torch.argmax(logits, -1)
        else:
            bs = int(logits.shape[0])
            dev = logits.device
            logits_c = (
                logits.contiguous()
                if logits.dtype in (torch.float32, torch.bfloat16)
                else logits.to(torch.float32).contiguous()
            )
            if sampling_info.is_all_greedy:
                temps = torch.zeros((bs,), dtype=torch.float32, device=dev)
                top_ps = torch.ones((bs,), dtype=torch.float32, device=dev)
                top_ks = torch.full((bs,), -1, dtype=torch.int32, device=dev)
                min_ps = torch.zeros((bs,), dtype=torch.float32, device=dev)
                seeds = torch.zeros((bs, 2), dtype=torch.int32, device=dev)
            else:
                temps = sampling_info.temperatures.reshape(bs).to(torch.float32).contiguous()
                top_ps = sampling_info.top_ps.reshape(bs).to(torch.float32).contiguous()
                top_ks = sampling_info.top_ks.reshape(bs).to(torch.int32).contiguous()
                if sampling_info.need_min_p_sampling and sampling_info.min_ps is not None:
                    min_ps = sampling_info.min_ps.reshape(bs).to(torch.float32).contiguous()
                else:
                    min_ps = torch.zeros((bs,), dtype=torch.float32, device=dev)

                if sampling_info.sampling_seed is not None:
                    s0 = sampling_info.sampling_seed.reshape(bs).to(torch.int32)
                    s1 = (
                        positions.reshape(bs).to(torch.int32)
                        if positions is not None and positions.numel() == bs
                        else torch.zeros_like(s0)
                    )
                    seeds = torch.stack([s0, s1], dim=-1).contiguous()
                else:
                    seeds = self._next_seeds(bs, dev)

            out_i32 = torch.empty((bs,), dtype=torch.int32, device=dev)
            if use_scalar_logprob:
                out_cl = torch.empty((bs,), dtype=torch.float32, device=dev)
                out_lse = torch.empty((bs,), dtype=torch.float32, device=dev)
                logprob_unscaled = bool(
                    sampling_info.is_all_greedy or SGLANG_RETURN_ORIGINAL_LOGPROB
                )
                torch.ops.gaudi.sample_vocab_out(
                    logits_c,
                    temps,
                    top_ps,
                    top_ks,
                    min_ps,
                    seeds,
                    out_i32,
                    True,
                    out_cl,
                    out_lse,
                    logprob_unscaled,
                )
                min_f = torch.finfo(logits.dtype).min
                token_lp = (out_cl - out_lse).clamp(min=min_f)
                logits_output.next_token_logprobs = token_lp.to(logits.dtype)
            else:
                torch.ops.gaudi.sample_vocab_out(
                    logits_c, temps, top_ps, top_ks, min_ps, seeds, out_i32, True
                )
            batch_next_token_ids = out_i32.to(torch.int64)

            if needs_full_logprobs and not SGLANG_RETURN_ORIGINAL_LOGPROB:
                scaled = logits_c / temps.unsqueeze(-1)
                logprobs = torch.nn.functional.log_softmax(scaled, dim=-1)

        if needs_full_logprobs:
            if SGLANG_RETURN_ORIGINAL_LOGPROB and original_logprobs is not None:
                logprobs = original_logprobs
            logprob_result = self.output_logprob_processor.compute_logprobs(
                logprobs,
                top_logprobs_nums,
                token_ids_logprobs,
                batch_next_token_ids,
            )
            logprob_result.write_output_to(logits_output)

        self._sync_token_ids_across_tp(batch_next_token_ids, sampling_info)
        return batch_next_token_ids


def register_gaudi_sampler() -> None:
    global _SAMPLER_REGISTERED
    if _SAMPLER_REGISTERED:
        return
    register_sampler_backend("gaudi", GaudiSampler)
    _SAMPLER_REGISTERED = True
    logger.debug("Registered GaudiSampler backend")
