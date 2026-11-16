"""Full-scale Phase 6 MoE & Gated DeltaNet numerical, concurrency, TP/EP<=8, and breakdown evaluation."""

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("SGLANG_PLATFORM", "gaudirt")

assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
assert os.environ.get("SGLANG_PLATFORM") == "gaudirt"
assert "PT_HPU_LAZY_MODE" not in os.environ
assert "habana_frameworks" not in sys.modules

import gaudirt
import torch
from sglang.srt.managers.scheduler import Scheduler
from sglang_gaudirt.platform import GaudiRTSRTPlatform

QWEN3_NEXT_SHA256 = "50d72caa4adaf8f45a44e250ca0c32c990e90f6c18fcc21616e18b4398d69704"
HUNYUAN_V3_SHA256 = "bcf21fe22dafbf739b009eb3ea0c996251c08c69b07d5a61284e735ae6d184ff"
QWEN2_MOE_SHA256 = "09b1ab45898e468a693c99b31b017d230899aa55df06922e9e26128c14ddc238"
_FORBIDDEN_MAP_MARKERS = ("libhabana_pytorch", "gaudi-pytorch-bridge", "habana_frameworks")

_EVAL_ROLE = os.environ.get("GAUDIRT_P6_ROLE", "gate_bench")
_CAPTURE_LOGITS_DIR = os.environ.get("GAUDIRT_P6_LOGITS_DIR", "")
_BREAKDOWN_OUT_DIR = os.environ.get("GAUDIRT_P6_BREAKDOWN_DIR", "")

_orig_get_internal_state = Scheduler.get_internal_state


def _state_with_tp_ep_measurement(self, request):
    result = _orig_get_internal_state(self, request)
    sched_summary = None
    try:
        model_runner = getattr(getattr(self, "tp_worker", None), "model_runner", None)
        fwd = getattr(getattr(model_runner, "model", None), "forward", None)
        exec_obj = getattr(fwd, "_gaudirt_last_execution", None)
        if exec_obj is not None and hasattr(exec_obj, "runner"):
            raw_sched = list(exec_obj.runner.schedule_summary())
            counts = Counter(k for k, _, _ in raw_sched)
            sched_summary = {
                "total_ops": len(raw_sched),
                "by_kind": dict(sorted(counts.items())),
                "dual_stream_collectives": sum(
                    1 for k, _, dual in raw_sched if k == "collective_start" and dual
                ),
            }
    except Exception:
        sched_summary = None

    from sglang.srt.distributed import get_tp_group

    tp_group = get_tp_group()
    tp_rank = int(tp_group.rank_in_group)
    tp_size = int(tp_group.world_size)
    dev_idx = int(torch.gaudirt.current_device())
    local_m = {
        "tp_rank": tp_rank,
        "device_index": dev_idx,
        "physical_module_id": int(gaudirt._C.visible_module_for_device(dev_idx)),
        "peak_allocated_bytes": int(gaudirt.max_memory_allocated()),
        "allocated_bytes": int(gaudirt.memory_allocated()),
        "recipe_cache": list(gaudirt.recipe_cache_stats()),
        "schedule_summary": sched_summary,
    }
    cpu_group = tp_group.cpu_group if tp_size > 1 else None
    if tp_size > 1 and cpu_group is not None:
        gathered = [None] * tp_size
        torch.distributed.all_gather_object(gathered, local_m, group=cpu_group)
        result.internal_state["gaudirt_tp_measurements"] = gathered
    else:
        result.internal_state["gaudirt_tp_measurements"] = [local_m]
    return result


Scheduler.get_internal_state = _state_with_tp_ep_measurement

# Logit capture is strictly restricted to non-timed parity/determinism roles.
if _CAPTURE_LOGITS_DIR and _EVAL_ROLE in ("parity_ref", "parity_cold", "parity_warm"):
    _orig_prepare_capture = GaudiRTSRTPlatform.prepare_model_forward

    def _capture_prepare(self, forward):
        compiled = _orig_prepare_capture(self, forward)
        prefill_idx = 0

        def _wrapped(*args, **kwargs):
            nonlocal prefill_idx
            out = compiled(*args, **kwargs)
            from sglang.srt.distributed import get_tp_group
            from sglang.srt.model_executor.forward_batch_info import ForwardMode

            batch = args[2]
            if batch.forward_mode == ForwardMode.EXTEND and int(get_tp_group().rank_in_group) == 0:
                logits_cpu = out.next_token_logits[-1:].detach().cpu().contiguous()
                assert torch.isfinite(logits_cpu).all(), "non-finite prefill logits"
                out_dir = Path(_CAPTURE_LOGITS_DIR)
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.save(logits_cpu, out_dir / f"prefill_{prefill_idx}.pt")
                prefill_idx += 1
            if hasattr(compiled, "_gaudirt_last_execution"):
                _wrapped._gaudirt_last_execution = compiled._gaudirt_last_execution
            return out

        return _wrapped

    GaudiRTSRTPlatform.prepare_model_forward = _capture_prepare

# Segment hardware event profiling is strictly isolated to the breakdown role.
if _EVAL_ROLE == "breakdown" and _BREAKDOWN_OUT_DIR:
    import gaudirt.compiler as _comp_mod

    _orig_gaudirt_backend = _comp_mod.gaudirt_backend
    _orig_prepare_prof = GaudiRTSRTPlatform.prepare_model_forward
    _all_executors: list = []
    _prof_captured_tags: set[str] = set()
    _prof_step_counter = 0

    def _tracking_backend(graph, inputs):
        compiled_fn = _orig_gaudirt_backend(graph, inputs)
        ex = getattr(compiled_fn, "__self__", None)
        if ex is not None and hasattr(ex, "runner") and ex not in _all_executors:
            _all_executors.append(ex)
        return compiled_fn

    def _ensure_exec_events(ex):
        if hasattr(ex, "_bd_events"):
            return
        sched = list(ex.runner.schedule_summary())
        ex._bd_sched = sched
        ex._bd_events = [
            (gaudirt.Event(enable_timing=True), gaudirt.Event(enable_timing=True))
            for _ in range(len(sched))
        ]
        for s_ev, e_ev in ex._bd_events:
            s_ev.record()
            e_ev.record()
        for s_ev, e_ev in ex._bd_events:
            s_ev.synchronize()
            e_ev.synchronize()

    def _breakdown_prepare(self, forward):
        compiled = _orig_prepare_prof(self, forward)
        whole_events: list = []

        def _wrapped(*args, **kwargs):
            global _prof_step_counter
            _prof_step_counter += 1
            out_dir = Path(_BREAKDOWN_OUT_DIR)
            arm_file = out_dir / "arm_tag.txt"
            tag = arm_file.read_text().strip() if arm_file.exists() else ""
            if not tag or tag in _prof_captured_tags or not _all_executors:
                out = compiled(*args, **kwargs)
                for ex in _all_executors:
                    _ensure_exec_events(ex)
                if not whole_events and _all_executors:
                    ws, we = gaudirt.Event(enable_timing=True), gaudirt.Event(enable_timing=True)
                    ws.record()
                    we.record()
                    ws.synchronize()
                    we.synchronize()
                    whole_events.extend([ws, we])
                if hasattr(compiled, "_gaudirt_last_execution"):
                    _wrapped._gaudirt_last_execution = compiled._gaudirt_last_execution
                return out

            for ex in _all_executors:
                _ensure_exec_events(ex)
                ex.profile_host_ms = None
                ex.profile(ex._bd_events)

            from sglang.srt.distributed import get_tp_group

            tp_rank = int(get_tp_group().rank_in_group)
            whole_start, whole_end = whole_events[0], whole_events[1]
            cache_before = list(gaudirt.recipe_cache_stats())
            whole_start.record()
            t_sub0 = time.perf_counter_ns()
            try:
                out = compiled(*args, **kwargs)
            finally:
                for ex in _all_executors:
                    ex.profile(None)
            t_sub1 = time.perf_counter_ns()
            whole_end.record()
            whole_end.synchronize()
            whole_start.synchronize()
            cache_after = list(gaudirt.recipe_cache_stats())
            assert cache_after[1] == cache_before[1], (cache_before, cache_after)

            active_ex = next((ex for ex in _all_executors if ex.profile_host_ms is not None), None)
            assert active_ex is not None, "No _SegmentExecution recorded profile_host_ms"
            host_calls = list(active_ex.profile_host_ms)
            by_kind_stream = defaultdict(float)
            by_kind_host = defaultdict(float)
            by_kind_count = defaultdict(int)
            for idx, h_ms in enumerate(host_calls):
                kind = active_ex._bd_sched[idx][0]
                if kind == "view":
                    st_ms = 0.0
                else:
                    s_ev, e_ev = active_ex._bd_events[idx]
                    s_ev.synchronize()
                    e_ev.synchronize()
                    st_ms = float(s_ev.elapsed_time(e_ev))
                by_kind_stream[kind] += st_ms
                by_kind_host[kind] += float(h_ms)
                by_kind_count[kind] += 1

            _prof_captured_tags.add(tag)
            if tp_rank == 0:
                rec = {
                    "tag": tag,
                    "step": _prof_step_counter,
                    "token_rows": int(args[0].numel()) if args and hasattr(args[0], "numel") else -1,
                    "host_submit_ms": (t_sub1 - t_sub0) / 1e6,
                    "whole_stream_ms": float(whole_start.elapsed_time(whole_end)),
                    "by_kind_count": dict(sorted(by_kind_count.items())),
                    "by_kind_host_ms": {k: round(v, 4) for k, v in sorted(by_kind_host.items())},
                    "by_kind_stream_ms": {k: round(v, 4) for k, v in sorted(by_kind_stream.items())},
                    "cache_before": cache_before,
                    "cache_after": cache_after,
                }
                (out_dir / f"breakdown_{tag}.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
                print("STEP_BREAKDOWN", json.dumps(rec, sort_keys=True), flush=True)
            if hasattr(compiled, "_gaudirt_last_execution"):
                _wrapped._gaudirt_last_execution = compiled._gaudirt_last_execution
            return out

        return _wrapped

    _comp_mod.gaudirt_backend = _tracking_backend
    GaudiRTSRTPlatform.prepare_model_forward = _breakdown_prepare


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_upstream_models_untouched() -> dict[str, str]:
    checks = {
        "sglang.srt.models.qwen3_next": QWEN3_NEXT_SHA256,
        "sglang.srt.models.hunyuan_v3": HUNYUAN_V3_SHA256,
        "sglang.srt.models.qwen2_moe": QWEN2_MOE_SHA256,
    }
    out = {}
    for mod_name, expected in checks.items():
        spec = importlib.util.find_spec(mod_name)
        assert spec is not None and spec.origin is not None, f"Cannot locate {mod_name}"
        actual = _file_sha256(spec.origin)
        assert actual == expected, f"Upstream {mod_name} modified: {actual} != {expected}"
        out[Path(spec.origin).name] = actual
    return out


def _query_hl_smi() -> dict:
    cmd = [
        "hl-smi",
        "-Q",
        "index,module_id,memory.total,memory.used,memory.free",
        "-f",
        "csv,noheader,nounits",
    ]
    output = subprocess.check_output(cmd, text=True)
    devices = {}
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            mod_id = int(parts[1])
            devices[str(mod_id)] = {
                "index": int(parts[0]),
                "module_id": mod_id,
                "total_mib": int(parts[2]),
                "used_mib": int(parts[3]),
                "free_mib": int(parts[4]),
            }
    return devices


def _collect_rank_measurements(engine, expected_tp_size: int) -> list[dict]:
    info = engine.get_server_info()
    found_by_rank = {}

    def _walk(obj):
        if isinstance(obj, dict):
            if "gaudirt_tp_measurements" in obj:
                for m in obj["gaudirt_tp_measurements"]:
                    if isinstance(m, dict) and "tp_rank" in m:
                        found_by_rank[int(m["tp_rank"])] = m
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(info)
    assert len(found_by_rank) == expected_tp_size, (
        f"Expected {expected_tp_size} TP rank measurements, got {sorted(found_by_rank.keys())}"
    )
    return [found_by_rank[r] for r in range(expected_tp_size)]


def _audit_and_shutdown(engine) -> list[dict]:
    watchdog = engine.tokenizer_manager._subprocess_watchdog
    workers = list(zip(watchdog._names, watchdog._processes))
    gaudirt._audit_legacy_bridge()
    worker_pids = []
    for name, proc in workers:
        assert proc.is_alive(), f"Worker {name} ({proc.pid}) died before shutdown"
        worker_pids.append({"name": name, "pid": int(proc.pid)})
        mapped = Path(f"/proc/{proc.pid}/maps").read_text(errors="replace").lower()
        assert not any(bad in mapped for bad in _FORBIDDEN_MAP_MARKERS), (
            f"Forbidden legacy bridge mapped in worker {name} (pid={proc.pid})"
        )
    engine.shutdown()
    for name, proc in workers:
        assert proc.exitcode == 0, f"Worker {name} exited with {proc.exitcode}"
    return worker_pids


def _logit_metrics(ref_bf16: torch.Tensor, cand_bf16: torch.Tensor) -> dict:
    ref = ref_bf16.double().reshape(-1)
    cand = cand_bf16.double().reshape(-1)
    diff = cand - ref
    max_abs = float(diff.abs().max().item())
    rel_l2 = float(
        torch.linalg.vector_norm(diff).item() / max(torch.linalg.vector_norm(ref).item(), 1e-30)
    )
    cos = float(torch.nn.functional.cosine_similarity(ref.unsqueeze(0), cand.unsqueeze(0)).item())
    log_p = torch.log_softmax(ref, dim=-1)
    log_q = torch.log_softmax(cand, dim=-1)
    p = log_p.exp()
    kl = float(torch.sum(p * (log_p - log_q)).clamp_min(0.0).item())
    vals, idxs = torch.topk(ref, k=min(8, ref.numel()))
    top12_gap = float((vals[0] - vals[1]).item())
    top1_ref = int(idxs[0].item())
    top1_cand = int(cand.argmax().item())
    top2_hit = top1_cand in {int(idxs[0].item()), int(idxs[1].item())}
    return {
        "bit_exact": bool(torch.equal(ref_bf16.view(torch.uint8), cand_bf16.view(torch.uint8))),
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "cosine_similarity": cos,
        "kl_ref_to_cand": kl,
        "top1_ref": top1_ref,
        "top1_cand": top1_cand,
        "top12_gap": top12_gap,
        "top1_match": top1_ref == top1_cand,
        "top2_hit": top2_hit,
    }


def _build_natural_prompt_fn(model_dir: Path, config: dict):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False
    )
    repo_root = Path(__file__).resolve().parents[2]
    doc_candidates = [
        repo_root / "README.md",
        Path(__file__).resolve().parent / "README.md",
    ]
    corpus_text = "\n\n".join(p.read_text(encoding="utf-8") for p in doc_candidates if p.exists())
    while len(corpus_text) < 60000:
        corpus_text = corpus_text + "\n\n" + corpus_text

    bos_id = config.get("bos_token_id")
    if isinstance(bos_id, list):
        bos_id = bos_id[0] if bos_id else None

    prefix: list[int] = []
    suffix: list[int] = []
    if getattr(tokenizer, "chat_template", None):
        marker = "GaudiPhase6ValidationMarker"
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if isinstance(rendered, str) and rendered.count(marker) == 1:
            before, after = rendered.split(marker)
            prefix = list(tokenizer.encode(before, add_special_tokens=False))
            suffix = list(tokenizer.encode(after, add_special_tokens=False))

    if not prefix and bos_id is not None:
        prefix = [int(bos_id)]

    intro = list(tokenizer.encode("Technical system architecture document:\n", add_special_tokens=False))
    outro_en = list(
        tokenizer.encode(
            "\nSummarize the architecture above clearly in coherent technical prose, "
            "explaining the execution pipeline, memory hierarchy, and parallelism.",
            add_special_tokens=False,
        )
    )
    doc_ids = list(tokenizer.encode(corpus_text, add_special_tokens=False))
    assert len(doc_ids) >= 8192, f"Document corpus too short: {len(doc_ids)} tokens"

    def build_ids(length: int, seed_offset: int = 0) -> list[int]:
        overhead = len(prefix) + len(intro) + len(outro_en) + len(suffix)
        if length <= overhead + 4:
            base = prefix + doc_ids[seed_offset : seed_offset + max(1, length - len(prefix))]
            return base[:length]
        body_len = length - overhead
        start = (seed_offset * 53) % max(1, len(doc_ids) - body_len - 1)
        res = prefix + intro + doc_ids[start : start + body_len] + outro_en + suffix
        assert len(res) == length, (len(res), length)
        return res

    return build_ids, tokenizer


def _is_hybrid_linear_config(config: dict) -> bool:
    return bool(
        "linear_conv_kernel_dim" in config
        or "linear_attention" in (config.get("layer_types") or ())
    )


def _create_engine(
    model_dir: Path,
    config: dict,
    tp_size: int,
    ep_size: int,
    max_running_requests: int,
    max_total_tokens: int,
    context_length: int,
    mem_fraction_static: float,
    page_size: int,
    chunked_prefill_size: int,
    disable_radix_cache: bool,
):
    from sglang.srt.entrypoints.engine import Engine

    is_hybrid = _is_hybrid_linear_config(config)
    kwargs = dict(
        model_path=str(model_dir),
        skip_tokenizer_init=True,
        device="gaudirt",
        dtype="bfloat16",
        attention_backend="gaudirt",
        tp_size=tp_size,
        ep_size=ep_size,
        moe_a2a_backend="none",
        max_running_requests=max_running_requests,
        max_total_tokens=max_total_tokens,
        context_length=context_length,
        mem_fraction_static=mem_fraction_static,
        page_size=page_size,
        chunked_prefill_size=chunked_prefill_size,
        disable_cuda_graph=True,
        disable_radix_cache=True if is_hybrid else disable_radix_cache,
        disable_overlap_schedule=True,
        stream_interval=1,
        trust_remote_code=False,
        log_level="warning",
    )
    if is_hybrid:
        kwargs["max_mamba_cache_size"] = max(64, max_running_requests * 2)
    return Engine(**kwargs)


def run_gate_or_bench(args: argparse.Namespace, upstream_sha: dict[str, str]) -> dict:
    model_dir = Path(args.model_path)
    config = json.loads((model_dir / "config.json").read_text())
    ids_fn, tokenizer = _build_natural_prompt_fn(model_dir, config)
    prompt_lengths = [int(x) for x in args.prompts.split(",") if x.strip()]
    bench_lengths = [int(x) for x in args.bench_prompts.split(",") if x.strip()]

    if _CAPTURE_LOGITS_DIR and _EVAL_ROLE in ("parity_ref", "parity_cold", "parity_warm"):
        cap_dir = Path(_CAPTURE_LOGITS_DIR)
        cap_dir.mkdir(parents=True, exist_ok=True)
        for stale in cap_dir.glob("prefill_*.pt"):
            stale.unlink()

    engine = _create_engine(
        model_dir=model_dir,
        config=config,
        tp_size=args.tp_size,
        ep_size=args.ep_size,
        max_running_requests=1,
        max_total_tokens=args.max_total_tokens,
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
        page_size=args.page_size,
        chunked_prefill_size=-1,
        disable_radix_cache=True,
    )

    timings = []
    generations = []
    try:
        prefix_136 = ids_fn(136, seed_offset=0)
        first = engine.generate(
            input_ids=prefix_136,
            sampling_params={"temperature": 0, "max_new_tokens": 2, "ignore_eos": True},
        )
        second = engine.generate(
            input_ids=prefix_136 + first["output_ids"][:1],
            sampling_params={"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
        )
        assert len(first["output_ids"]) == 2 and len(second["output_ids"]) == 1
        replay_ok = first["output_ids"][1:] == second["output_ids"]
        generations.append(
            {
                "prefix_tokens": 136,
                "outputs": first["output_ids"],
                "replay_outputs": second["output_ids"],
                "same_prefix_replay_match": replay_ok,
            }
        )
        assert replay_ok, generations[0]

        for p_idx, length in enumerate(prompt_lengths):
            gen = engine.generate(
                input_ids=ids_fn(length, seed_offset=p_idx + 1),
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": args.decode_steps,
                    "ignore_eos": True,
                },
            )
            toks = list(gen["output_ids"])
            assert len(toks) == args.decode_steps, (length, len(toks))
            generations.append(
                {
                    "prompt_tokens": length,
                    "output_ids": toks,
                    "text": tokenizer.decode(toks, skip_special_tokens=False),
                }
            )
            print("PROMPT_DONE", _EVAL_ROLE, length, len(toks), flush=True)

        rank_stats = _collect_rank_measurements(engine, args.tp_size)
        hl_during = _query_hl_smi()

        if _EVAL_ROLE == "parity_warm":
            for r_stat in rank_stats:
                assert r_stat["recipe_cache"][0] > 0 and r_stat["recipe_cache"][1] == 0, (
                    f"Expected >0 disk loads and 0 warm compiles on rank {r_stat['tp_rank']}, got {r_stat['recipe_cache']}"
                )

        if _EVAL_ROLE == "gate_bench":
            for b_idx, length in enumerate(bench_lengths):
                prompt = ids_fn(length, seed_offset=10 + b_idx)
                warmup = list(
                    engine.generate(
                        input_ids=prompt,
                        sampling_params={
                            "temperature": 0,
                            "max_new_tokens": args.bench_output,
                            "ignore_eos": True,
                        },
                        stream=True,
                    )
                )
                assert len(warmup[-1]["output_ids"]) == args.bench_output
                before_ranks = _collect_rank_measurements(engine, args.tp_size)

                t0 = time.perf_counter()
                first_at = last_at = None
                out_ids: list[int] = []
                for chunk in engine.generate(
                    input_ids=prompt,
                    sampling_params={
                        "temperature": 0,
                        "max_new_tokens": args.bench_output,
                        "ignore_eos": True,
                    },
                    stream=True,
                ):
                    now = time.perf_counter()
                    cur = chunk["output_ids"]
                    if len(cur) > len(out_ids):
                        if first_at is None:
                            assert len(cur) == 1, f"Expected 1 first token, got {len(cur)}"
                            first_at = now
                        last_at = now
                        out_ids = list(cur)

                assert len(out_ids) == args.bench_output and first_at is not None and last_at is not None
                after_ranks = _collect_rank_measurements(engine, args.tp_size)
                for b_stat, a_stat in zip(before_ranks, after_ranks):
                    assert (
                        a_stat["recipe_cache"][1] == b_stat["recipe_cache"][1]
                        and a_stat["recipe_cache"][2] == b_stat["recipe_cache"][2]
                    ), (
                        f"Unexpected compilation during timed run on rank {a_stat['tp_rank']}: "
                        f"{b_stat['recipe_cache']} -> {a_stat['recipe_cache']}"
                    )
                tpot_ms = (last_at - first_at) * 1000.0 / max(len(out_ids) - 1, 1)
                rec = {
                    "prompt_tokens": length,
                    "output_tokens": len(out_ids),
                    "ttft_ms": (first_at - t0) * 1000.0,
                    "tpot_ms": tpot_ms,
                    "decode_tok_per_s": 1000.0 / tpot_ms,
                    "sample_text_preview": tokenizer.decode(out_ids[:64], skip_special_tokens=False),
                    "ranks": after_ranks,
                }
                timings.append(rec)
                print(
                    "UNINSTRUMENTED_TIMING",
                    json.dumps(
                        {
                            "prompt": length,
                            "out": len(out_ids),
                            "ttft_ms": round(rec["ttft_ms"], 3),
                            "tpot_ms": round(rec["tpot_ms"], 3),
                            "decode_tok_s": round(rec["decode_tok_per_s"], 2),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        workers = _audit_and_shutdown(engine)

    hl_after = _query_hl_smi()
    comparisons = {}

    if args.cold_summary:
        cold_data = json.loads(Path(args.cold_summary).read_text())
        assert generations == cold_data["generations"], "Cold vs warm generated tokens differ"
        if args.cold_logits_dir and _CAPTURE_LOGITS_DIR:
            cold_files = sorted(Path(args.cold_logits_dir).glob("prefill_*.pt"))
            cur_files = sorted(Path(_CAPTURE_LOGITS_DIR).glob("prefill_*.pt"))
            assert len(cold_files) == len(cur_files) and len(cold_files) > 0
            for cf, wf in zip(cold_files, cur_files):
                c_t = torch.load(cf, weights_only=True)
                w_t = torch.load(wf, weights_only=True)
                assert torch.equal(c_t.view(torch.uint8), w_t.view(torch.uint8)), (
                    f"Cold vs warm prefill logits differ on {cf.name}"
                )
        comparisons["cold_vs_warm_bit_exact"] = True

    if args.ref_summary:
        ref_data = json.loads(Path(args.ref_summary).read_text())
        token_matches = []
        for g1, g2 in zip(ref_data["generations"][1:], generations[1:]):
            s1, s2 = g1["output_ids"], g2["output_ids"]
            prefix_agree = 0
            for a, b in zip(s1, s2):
                if a != b:
                    break
                prefix_agree += 1
            token_matches.append(
                {
                    "prompt_tokens": g2["prompt_tokens"],
                    "exact_match": s1 == s2,
                    "prefix_agree_tokens": prefix_agree,
                    "position_match_ratio": sum(1 for a, b in zip(s1, s2) if a == b) / max(len(s1), 1),
                }
            )
        logit_checks = []
        num_experts = int(
            config.get("num_experts")
            or config.get("n_routed_experts")
            or config.get("num_local_experts")
            or 0
        )
        ref_tp = int(ref_data.get("tp_size", args.tp_size))
        ref_ep = int(ref_data.get("ep_size", args.ep_size))
        cand_tp = int(args.tp_size)
        cand_ep = int(args.ep_size)
        cross_tp_rolling_moe = (
            (ref_tp != cand_tp or (ref_tp // max(ref_ep, 1)) != (cand_tp // max(cand_ep, 1)))
            and num_experts > 1
            and int(config["num_hidden_layers"]) >= 16
        )
        if args.ref_logits_dir and _CAPTURE_LOGITS_DIR:
            ref_files = sorted(Path(args.ref_logits_dir).glob("prefill_*.pt"))
            cand_files = sorted(Path(_CAPTURE_LOGITS_DIR).glob("prefill_*.pt"))
            assert len(ref_files) == len(cand_files) and len(ref_files) > 0
            for rf, cf in zip(ref_files, cand_files):
                m = _logit_metrics(torch.load(rf, weights_only=True), torch.load(cf, weights_only=True))
                m["step"] = cf.stem
                assert math.isfinite(m["max_abs"]) and math.isfinite(m["kl_ref_to_cand"]), f"Non-finite logit diff: {m}"
                if not cross_tp_rolling_moe:
                    assert m["cosine_similarity"] >= 0.995, f"Prefill cosine below 0.995: {m}"
                    assert m["top1_match"] or (m["top12_gap"] < 0.25 and m["top2_hit"]), (
                        f"Non-tie Top-1 mismatch: {m}"
                    )
                    assert m["kl_ref_to_cand"] <= 0.01, f"Same-TP / Dense KL exceeded 0.01: {m}"
                logit_checks.append(m)
        comparisons["vs_reference"] = {
            "ref_tp_size": ref_data.get("tp_size"),
            "ref_ep_size": ref_data.get("ep_size"),
            "cross_tp_rolling_moe_envelope": cross_tp_rolling_moe,
            "token_comparisons": token_matches,
            "prefill_logit_metrics": logit_checks,
        }

    return {
        "role": _EVAL_ROLE,
        "model_name": model_dir.name,
        "architectures": config.get("architectures"),
        "layers": int(config["num_hidden_layers"]),
        "tp_size": args.tp_size,
        "ep_size": args.ep_size,
        "upstream_sha256": upstream_sha,
        "rank_measurements": rank_stats,
        "generations": generations,
        "timings": timings,
        "comparisons": comparisons,
        "workers": workers,
        "hl_smi_during": hl_during,
        "hl_smi_after": hl_after,
    }


def run_concurrency_bench(args: argparse.Namespace, upstream_sha: dict[str, str]) -> dict:
    model_dir = Path(args.model_path)
    config = json.loads((model_dir / "config.json").read_text())
    ids_fn, _ = _build_natural_prompt_fn(model_dir, config)
    conc_levels = [int(x) for x in args.concurrency_levels.split(",") if x.strip()]
    prompt_lens = (160, 256, 384, 512)
    max_conc = max(conc_levels)

    engine = _create_engine(
        model_dir=model_dir,
        config=config,
        tp_size=args.tp_size,
        ep_size=args.ep_size,
        max_running_requests=max(32, max_conc),
        max_total_tokens=args.max_total_tokens,
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
        page_size=args.page_size,
        chunked_prefill_size=args.chunked_prefill_size,
        disable_radix_cache=True,
    )

    async def _drive_batch(
        concurrency: int,
        num_requests: int,
        seed_base: int,
        timed: bool,
        max_out_tokens: int,
        stagger: bool = True,
        fixed_prompt_len: int | None = None,
    ):
        sem = asyncio.Semaphore(concurrency)
        per_req = []

        async def _one(req_idx: int):
            p_len = (
                fixed_prompt_len
                if fixed_prompt_len is not None
                else prompt_lens[req_idx % len(prompt_lens)]
            )
            prompt = ids_fn(p_len, seed_offset=seed_base + req_idx * 7)
            async with sem:
                req_start = time.perf_counter()
                first_at = None
                last_at = None
                out_count = 0
                async for chunk in await engine.async_generate(
                    input_ids=prompt,
                    sampling_params={
                        "temperature": 0,
                        "max_new_tokens": max_out_tokens,
                        "ignore_eos": True,
                    },
                    stream=True,
                ):
                    now = time.perf_counter()
                    cur = len(chunk["output_ids"])
                    if cur > out_count:
                        if first_at is None:
                            first_at = now
                        last_at = now
                        out_count = cur
                assert out_count == max_out_tokens and first_at is not None and last_at is not None
                if timed:
                    per_req.append(
                        {
                            "prompt_tokens": p_len,
                            "output_tokens": out_count,
                            "ttft_ms": (first_at - req_start) * 1000.0,
                            "tpot_ms": (last_at - first_at) * 1000.0 / max(out_count - 1, 1),
                            "latency_ms": (last_at - req_start) * 1000.0,
                        }
                    )

        async def _staggered(req_idx: int):
            if stagger and req_idx > 0 and req_idx < concurrency:
                await asyncio.sleep(0.002 * req_idx)
            await _one(req_idx)

        wall_start = time.perf_counter()
        await asyncio.gather(*(_staggered(i) for i in range(num_requests)))
        wall_s = time.perf_counter() - wall_start
        return wall_s, per_req

    sweeps = []
    try:
        pow2_buckets = [c for c in (1, 2, 4, 8, 16, 32) if c <= max_conc]
        warm_counts = sorted(set(pow2_buckets + conc_levels))
        for b_idx, b_len in enumerate((16, 32, 64, 128, 256, 512)):
            engine.loop.run_until_complete(_drive_batch(1, 1, 50 + b_idx * 7, False, 4, False, b_len))
        for p_warm_idx, fixed_len in enumerate((None, 256, 512)):
            for idx, conc in enumerate(warm_counts):
                engine.loop.run_until_complete(
                    _drive_batch(conc, conc, 100 + p_warm_idx * 30 + idx * 5, False, 8, False, fixed_len)
                )
        for pass_id in range(2):
            m_before = _collect_rank_measurements(engine, args.tp_size)
            for idx, conc in enumerate(sorted(set(conc_levels))):
                warm_reqs = max(conc * args.req_multiplier, 4 if conc == 1 else conc)
                engine.loop.run_until_complete(
                    _drive_batch(conc, warm_reqs, 500 + pass_id * 100 + idx * 20, False, args.bench_output, True)
                )
            m_after = _collect_rank_measurements(engine, args.tp_size)
            if all(a["recipe_cache"][1] == b["recipe_cache"][1] for b, a in zip(m_before, m_after)):
                break

        for idx, conc in enumerate(conc_levels):
            num_requests = max(conc * args.req_multiplier, 4 if conc == 1 else conc)
            before_ranks = _collect_rank_measurements(engine, args.tp_size)
            wall_s, req_metrics = engine.loop.run_until_complete(
                _drive_batch(conc, num_requests, 900 + idx * 20, True, args.bench_output, True)
            )
            after_ranks = _collect_rank_measurements(engine, args.tp_size)
            for b_stat, a_stat in zip(before_ranks, after_ranks):
                assert (
                    a_stat["recipe_cache"][1] == b_stat["recipe_cache"][1]
                    and a_stat["recipe_cache"][2] == b_stat["recipe_cache"][2]
                ), (
                    f"Unexpected compilation during timed concurrency B={conc} on rank {a_stat['tp_rank']}: "
                    f"{b_stat['recipe_cache']} -> {a_stat['recipe_cache']}"
                )

            total_prompt = sum(r["prompt_tokens"] for r in req_metrics)
            total_out = sum(r["output_tokens"] for r in req_metrics)
            ttfts = sorted(r["ttft_ms"] for r in req_metrics)
            tpots = sorted(r["tpot_ms"] for r in req_metrics)
            p95_idx = min(len(ttfts) - 1, int(0.95 * (len(ttfts) - 1)))
            rec = {
                "concurrency": conc,
                "num_requests": num_requests,
                "total_prompt_tokens": total_prompt,
                "total_output_tokens": total_out,
                "wall_time_s": wall_s,
                "output_tokens_per_s": total_out / wall_s,
                "total_tokens_per_s": (total_prompt + total_out) / wall_s,
                "ttft_ms_p50": statistics.median(ttfts),
                "ttft_ms_p95": ttfts[p95_idx],
                "ttft_ms_mean": statistics.mean(ttfts),
                "tpot_ms_p50": statistics.median(tpots),
                "tpot_ms_mean": statistics.mean(tpots),
                "ranks": after_ranks,
            }
            sweeps.append(rec)
            print(
                "CONCURRENCY_SWEEP",
                f"tp={args.tp_size}/ep={args.ep_size}",
                f"B={conc}",
                json.dumps(
                    {
                        "out_tok_s": round(rec["output_tokens_per_s"], 2),
                        "total_tok_s": round(rec["total_tokens_per_s"], 2),
                        "ttft_p50_ms": round(rec["ttft_ms_p50"], 2),
                        "tpot_p50_ms": round(rec["tpot_ms_p50"], 2),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        hl_during = _query_hl_smi()
    finally:
        workers = _audit_and_shutdown(engine)

    return {
        "role": _EVAL_ROLE,
        "model_name": model_dir.name,
        "architectures": config.get("architectures"),
        "layers": int(config["num_hidden_layers"]),
        "tp_size": args.tp_size,
        "ep_size": args.ep_size,
        "upstream_sha256": upstream_sha,
        "sweeps": sweeps,
        "workers": workers,
        "hl_smi_during": hl_during,
        "hl_smi_after": _query_hl_smi(),
    }


def run_breakdown(args: argparse.Namespace, upstream_sha: dict[str, str]) -> dict:
    assert _BREAKDOWN_OUT_DIR, "GAUDIRT_P6_BREAKDOWN_DIR must be set for breakdown role"
    out_dir = Path(_BREAKDOWN_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("breakdown_*.json"):
        stale.unlink()
    arm_file = out_dir / "arm_tag.txt"
    if arm_file.exists():
        arm_file.unlink()

    model_dir = Path(args.model_path)
    config = json.loads((model_dir / "config.json").read_text())
    ids_fn, _ = _build_natural_prompt_fn(model_dir, config)

    engine = _create_engine(
        model_dir=model_dir,
        config=config,
        tp_size=args.tp_size,
        ep_size=args.ep_size,
        max_running_requests=32,
        max_total_tokens=args.max_total_tokens,
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
        page_size=args.page_size,
        chunked_prefill_size=-1,
        disable_radix_cache=True,
    )

    try:
        p1024 = ids_fn(1024, seed_offset=1)
        p4096 = ids_fn(4096, seed_offset=2)
        b16_prompts = [ids_fn(64, seed_offset=20 + i) for i in range(16)]

        # Warm all target shapes first so zero compiles happen during breakdown capture.
        engine.generate(
            input_ids=p1024,
            sampling_params={"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
        )
        engine.generate(
            input_ids=p4096,
            sampling_params={"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
        )
        engine.generate(
            input_ids=b16_prompts,
            sampling_params={"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
        )

        # Capture prefill_1024 (step 1 of generate) and decode_b1 (subsequent decode step)
        arm_file.write_text("prefill_1024")
        for idx, _ in enumerate(
            engine.generate(
                input_ids=p1024,
                sampling_params={"temperature": 0, "max_new_tokens": 16, "ignore_eos": True},
                stream=True,
            )
        ):
            if idx == 0:
                arm_file.write_text("decode_b1")

        # Capture prefill_4096
        arm_file.write_text("prefill_4096")
        engine.generate(
            input_ids=p4096,
            sampling_params={"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
        )

        # Capture prefill_b16x64 and decode_b16 deterministically using atomic B=16 batch
        arm_file.write_text("prefill_b16x64")
        for idx, _ in enumerate(
            engine.generate(
                input_ids=b16_prompts,
                sampling_params={"temperature": 0, "max_new_tokens": 16, "ignore_eos": True},
                stream=True,
            )
        ):
            if idx == 0:
                arm_file.write_text("decode_b16")
        arm_file.unlink(missing_ok=True)
        rank_stats = _collect_rank_measurements(engine, args.tp_size)
    finally:
        workers = _audit_and_shutdown(engine)

    captured = {}
    for bf in sorted(out_dir.glob("breakdown_*.json")):
        obj = json.loads(bf.read_text())
        captured[obj["tag"]] = obj

    return {
        "role": "breakdown_diagnostic_only_not_for_benchmark",
        "model_name": model_dir.name,
        "tp_size": args.tp_size,
        "ep_size": args.ep_size,
        "upstream_sha256": upstream_sha,
        "captured_steps": captured,
        "rank_measurements": rank_stats,
        "workers": workers,
        "hl_smi_after": _query_hl_smi(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--summary-path", required=True)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--ep-size", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--max-total-tokens", type=int, default=16384)
    parser.add_argument("--mem-fraction-static", type=float, default=0.75)
    parser.add_argument("--chunked-prefill-size", type=int, default=512)
    parser.add_argument("--prompts", default="137,1024")
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--bench-prompts", default="1024,4096")
    parser.add_argument("--bench-output", type=int, default=128)
    parser.add_argument("--concurrency-levels", default="1,8,16,32")
    parser.add_argument("--req-multiplier", type=int, default=2)
    parser.add_argument("--cold-summary", default="")
    parser.add_argument("--cold-logits-dir", default="")
    parser.add_argument("--ref-summary", default="")
    parser.add_argument("--ref-logits-dir", default="")
    args = parser.parse_args()

    upstream_sha = verify_upstream_models_untouched()
    summary_path = Path(args.summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    if _EVAL_ROLE in ("gate_bench", "parity_ref", "parity_cold", "parity_warm"):
        receipt = run_gate_or_bench(args, upstream_sha)
    elif _EVAL_ROLE == "concurrency_bench":
        receipt = run_concurrency_bench(args, upstream_sha)
    elif _EVAL_ROLE == "breakdown":
        receipt = run_breakdown(args, upstream_sha)
    else:
        raise ValueError(f"Unsupported GAUDIRT_P6_ROLE={_EVAL_ROLE!r}")

    summary_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print("PHASE6_FULL_EVAL_OK", _EVAL_ROLE, f"tp={args.tp_size}", f"ep={args.ep_size}", flush=True)


if __name__ == "__main__":
    main()
