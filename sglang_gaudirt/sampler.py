"""GaudiRT device vocabulary sampler integrated via SGLang 1.0 HookRegistry."""

from __future__ import annotations

import random
from typing import List

import torch


def _request_seed(req) -> int:
    seed = req.sampling_params.sampling_seed
    if seed is not None:
        return int(seed)
    cached = getattr(req, "_gaudirt_ephemeral_seed", None)
    if cached is None:
        cached = random.getrandbits(62)
        req._gaudirt_ephemeral_seed = cached
    return cached


def after_sampling_batch_from_schedule(result, self, batch, vocab_size: int):
    """Populate per-request sampling_seed on GaudiRT even without deterministic mode."""
    del vocab_size
    if (
        self.sampling_seed is None
        and str(self.device).startswith("gaudirt")
        and any(r.sampling_params.sampling_seed is not None for r in batch.reqs)
    ):
        seeds = [_request_seed(r) for r in batch.reqs]
        self.sampling_seed = torch.tensor(seeds, dtype=torch.int64).to(self.device)
    return result


def after_sampling_batch_merge(result, self, other):
    """Keep sampling_seed aligned when merging seeded and unseeded GaudiRT batches."""
    if not str(self.device).startswith("gaudirt"):
        return result
    if self.sampling_seed is not None and other.sampling_seed is None:
        other_len = len(other)
        pad = torch.tensor(
            [random.getrandbits(62) for _ in range(other_len)],
            dtype=torch.int64,
        ).to(self.device)
        self.sampling_seed = torch.cat([self.sampling_seed, pad])
    elif self.sampling_seed is None and other.sampling_seed is not None:
        other_len = len(other.sampling_seed)
        self_len = len(self) - other_len
        pad = torch.tensor(
            [random.getrandbits(62) for _ in range(self_len)],
            dtype=torch.int64,
        ).to(self.device)
        self.sampling_seed = torch.cat([pad, other.sampling_seed])
    return result


def _sync_token_ids_across_tp(batch_next_token_ids: torch.Tensor, sampling_info) -> None:
    """Broadcast rank-0 sampled tokens across TP (HCCL does not reduce int64)."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.sampler import SYNC_TOKEN_IDS_ACROSS_TP
    from sglang.srt.runtime_context import get_parallel

    tp_coord = (
        get_parallel().attn_tp_group if is_dp_attention_enabled() else get_tp_group()
    )
    if tp_coord.world_size > 1 and (
        not sampling_info.is_all_greedy
        or SYNC_TOKEN_IDS_ACROSS_TP
        or bool(sampling_info.grammars)
    ):
        tp_coord.broadcast(batch_next_token_ids, src=0)


def sample_next_tokens(
    sampler_self,
    logits_output,
    sampling_info,
    return_logprob: bool,
    top_logprobs_nums: List[int],
    token_ids_logprobs: List[List[int]],
    positions: torch.Tensor,
    *,
    logprob_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute greedy or stochastic sampling on GaudiRT logits without CUDA/Triton ops."""
    from sglang.srt.layers.sampler import SGLANG_RETURN_ORIGINAL_LOGPROB

    del logprob_logits
    logits = sampler_self._preprocess_logits(logits_output.next_token_logits, sampling_info)

    if sampling_info.is_all_greedy:
        batch_next_token_ids = torch.argmax(logits, -1)
        logprobs = (
            torch.nn.functional.log_softmax(logits, dim=-1) if return_logprob else None
        )
    else:
        logprobs = None
        if return_logprob:
            scaled_logits = (
                logits
                if SGLANG_RETURN_ORIGINAL_LOGPROB
                else logits / sampling_info.temperatures
            )
            logprobs = torch.nn.functional.log_softmax(scaled_logits, dim=-1)
        batch_next_token_ids = torch.ops.gaudirt.sample_from_logits.default(
            logits,
            sampling_info.temperatures,
            sampling_info.top_ps,
            sampling_info.top_ks,
            sampling_info.min_ps,
            sampling_info.sampling_seed,
            positions,
            True,
        )

    _sync_token_ids_across_tp(batch_next_token_ids, sampling_info)

    if return_logprob:
        # OutputLogprobProcessor runs topk() which executes on CPU (cold diagnostic path).
        logprob_result = sampler_self.output_logprob_processor.compute_logprobs(
            logprobs.detach().cpu(),
            top_logprobs_nums,
            token_ids_logprobs,
            batch_next_token_ids.detach().cpu(),
        )
        logprob_result.write_output_to(logits_output)

    return batch_next_token_ids
