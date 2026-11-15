"""Phase 6 TP/EP (1,1)/(2,2)/(4,4)/(4,2) parity and uninstrumented serving acceptance test."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("SGLANG_PLATFORM", "gaudirt")

assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
assert os.environ.get("SGLANG_PLATFORM") == "gaudirt"
assert "habana_frameworks" not in sys.modules

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import phase6_test_utils as u

u.install_env_worker_hooks()

TOPOLOGIES = [
    (1, 1, "0"),
    (2, 2, "0,1"),
    (4, 4, "0,1,2,3"),
    (4, 2, "0,1,2,3"),
]


def _make_prompt(seed_offset: int, length: int) -> list[int]:
    return [int((23 + (i + 1) * (seed_offset + 9)) % 480 + 16) for i in range(length)]


def _engine_kwargs(ckpt_dir: str, tp_size: int, ep_size: int, is_hybrid: bool = False) -> dict:
    kwargs = dict(
        model_path=ckpt_dir,
        skip_tokenizer_init=True,
        device="gaudirt",
        dtype="bfloat16",
        attention_backend="gaudirt",
        disable_cuda_graph=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        context_length=512,
        max_total_tokens=4096,
        max_running_requests=32,
        mem_fraction_static=0.2,
        tp_size=tp_size,
        ep_size=ep_size,
        moe_a2a_backend="none",
        trust_remote_code=False,
    )
    if is_hybrid:
        kwargs["max_mamba_cache_size"] = 64
    return kwargs


def _run_worker(args: argparse.Namespace) -> None:
    u.verify_upstream_model_sha256()
    u.verify_legacy_bridge_clean()

    if args.worker_role not in ("parity", "throughput"):
        raise ValueError(f"Unknown worker_role={args.worker_role!r}")

    from sglang.srt.entrypoints.engine import Engine

    engine = Engine(
        **_engine_kwargs(
            args.ckpt_dir,
            args.tp_size,
            args.ep_size,
            is_hybrid=(args.model == "qwen3_next"),
        )
    )
    result: dict = {
        "worker_role": args.worker_role,
        "model": args.model,
        "quant_mode": args.quant_mode,
        "tp_size": args.tp_size,
        "ep_size": args.ep_size,
    }
    try:
        if args.worker_role == "parity":
            prompt_a = _make_prompt(15, 17)
            prompt_b = _make_prompt(37, 35)
            sp = {"temperature": 0.0, "max_new_tokens": 6, "ignore_eos": True}
            cap_dir = Path(args.capture_dir)
            (cap_dir / "armed").write_text("1")
            out_a = engine.generate(input_ids=prompt_a, sampling_params=sp)
            out_b = engine.generate(input_ids=prompt_b, sampling_params=sp)
            (cap_dir / "frozen").write_text("1")
            ids_a = [int(x) for x in out_a["output_ids"]]
            ids_b = [int(x) for x in out_b["output_ids"]]
            assert len(ids_a) == 6 and len(ids_b) == 6, (len(ids_a), len(ids_b))
            rank_states = u.extract_phase6_state(engine, args.tp_size)
            result.update(
                {
                    "prompt_a": prompt_a,
                    "prompt_b": prompt_b,
                    "output_ids_a": ids_a,
                    "output_ids_b": ids_b,
                    "rank_recipe_cache_stats": [s["recipe_cache_stats"] for s in rank_states],
                }
            )
        else:
            warm_sp = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}
            b1_prompt = _make_prompt(51, 16)
            b16_prompts = [_make_prompt(200 + i * 7, 16) for i in range(16)]
            w1 = engine.generate(input_ids=b1_prompt, sampling_params=warm_sp)
            assert len(w1["output_ids"]) == 128
            w16 = engine.generate(input_ids=b16_prompts, sampling_params=warm_sp)
            assert len(w16) == 16 and all(len(item["output_ids"]) == 128 for item in w16)

            before_ranks = u.extract_phase6_state(engine, args.tp_size)
            bench_sp = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

            t0 = time.perf_counter()
            r1 = engine.generate(input_ids=b1_prompt, sampling_params=bench_sp)
            elapsed_b1 = time.perf_counter() - t0
            assert len(r1["output_ids"]) == 128

            t1 = time.perf_counter()
            r16 = engine.generate(input_ids=b16_prompts, sampling_params=bench_sp)
            elapsed_b16 = time.perf_counter() - t1
            assert len(r16) == 16 and all(len(item["output_ids"]) == 128 for item in r16)

            after_ranks = u.extract_phase6_state(engine, args.tp_size)
            for br, ar in zip(before_ranks, after_ranks):
                b_stats = br["recipe_cache_stats"]
                a_stats = ar["recipe_cache_stats"]
                assert a_stats[1] == b_stats[1] and a_stats[2] == b_stats[2], (
                    f"Unexpected compilation during timed throughput on rank {ar['tp_rank']}: "
                    f"{b_stats} -> {a_stats}"
                )

            result.update(
                {
                    "b1": {
                        "steps": 128,
                        "total_tokens": 128,
                        "elapsed_s": elapsed_b1,
                        "tok_per_s": 128.0 / elapsed_b1,
                        "ms_per_step": elapsed_b1 * 1000.0 / 128.0,
                    },
                    "b16": {
                        "batch_size": 16,
                        "steps": 128,
                        "total_tokens": 16 * 128,
                        "elapsed_s": elapsed_b16,
                        "tok_per_s": (16.0 * 128.0) / elapsed_b16,
                        "ms_per_step": elapsed_b16 * 1000.0 / 128.0,
                    },
                    "timed_compile_deltas": [
                        [ar["recipe_cache_stats"][1] - br["recipe_cache_stats"][1], ar["recipe_cache_stats"][2] - br["recipe_cache_stats"][2]]
                        for br, ar in zip(before_ranks, after_ranks)
                    ],
                }
            )
    finally:
        u.audit_and_shutdown_engine(engine)

    Path(args.worker_out).write_text(json.dumps(result, indent=2))


def _spawn_worker(
    *,
    role: str,
    model_name: str,
    quant_mode: str,
    tp_size: int,
    ep_size: int,
    visible_modules: str,
    ckpt_dir: Path,
    cache_dir: Path,
    capture_dir: Path | None,
    out_json: Path,
) -> dict:
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["SGLANG_PLATFORM"] = "gaudirt"
    env["HABANA_VISIBLE_MODULES"] = visible_modules
    env["GAUDIRT_RECIPE_CACHE"] = str(cache_dir)
    env["GAUDIRT_PHASE6_WORKER_ROLE"] = role
    if capture_dir is not None:
        env["GAUDIRT_PHASE6_CAPTURE_DIR"] = str(capture_dir)
    else:
        env.pop("GAUDIRT_PHASE6_CAPTURE_DIR", None)
    env.pop("GAUDIRT_SENTINEL_MODE", None)
    env.pop("PT_HPU_LAZY_MODE", None)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-role",
        role,
        "--model",
        model_name,
        "--quant-mode",
        quant_mode,
        "--tp-size",
        str(tp_size),
        "--ep-size",
        str(ep_size),
        "--ckpt-dir",
        str(ckpt_dir),
        "--worker-out",
        str(out_json),
    ]
    if capture_dir is not None:
        cmd.extend(["--capture-dir", str(capture_dir)])

    proc = subprocess.run(cmd, env=env, text=True)
    assert proc.returncode == 0, (
        f"Worker {role} ({model_name}/{quant_mode}/tp{tp_size}/ep{ep_size}) failed rc={proc.returncode}"
    )
    return json.loads(out_json.read_text())


def _load_steps(capture_dir: Path, expected_count: int) -> list[dict]:
    files = sorted(capture_dir.glob("step_*.pt"))
    assert len(files) == expected_count, f"Expected {expected_count} steps in {capture_dir}, got {len(files)}"
    return [torch.load(p, map_location="cpu", weights_only=True) for p in files]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["qwen3_next", "hunyuan_v3"])
    parser.add_argument("--quant-modes", nargs="+", default=["bf16", "fp8", "mxfp4"])
    parser.add_argument("--work-dir", default="/tmp/phase6_tp_ep_serving")
    parser.add_argument("--receipt", default="")
    parser.add_argument("--worker-role", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--quant-mode", default="")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--capture-dir", default="")
    parser.add_argument("--worker-out", default="")
    args = parser.parse_args()

    if args.worker_role:
        _run_worker(args)
        return

    sha_audit = u.verify_upstream_model_sha256()
    work_dir = Path(args.work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"upstream_sha256": sha_audit, "models": {}}

    for model_name in args.models:
        summary["models"][model_name] = {}
        build_fn = u.build_qwen3_next_checkpoint if model_name == "qwen3_next" else u.build_hunyuan_v3_checkpoint
        ref_fn = u.qwen3_next_cpu_ref if model_name == "qwen3_next" else u.hunyuan_v3_cpu_ref

        for qmode in args.quant_modes:
            mdir = work_dir / model_name / qmode
            ckpt_dir = build_fn(mdir / "ckpt", qmode)
            router_specs = u.load_frozen_router_specs(ckpt_dir)
            summary["models"][model_name][qmode] = {}
            tp1_steps = None

            for tp, ep, visible in TOPOLOGIES:
                topo_key = f"tp{tp}_ep{ep}"
                tdir = mdir / topo_key
                cache_dir = tdir / "recipe_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                cap_dir = tdir / "cap"
                mods = [int(x) for x in visible.split(",")]

                parity_res = _spawn_worker(
                    role="parity",
                    model_name=model_name,
                    quant_mode=qmode,
                    tp_size=tp,
                    ep_size=ep,
                    visible_modules=visible,
                    ckpt_dir=ckpt_dir,
                    cache_dir=cache_dir,
                    capture_dir=cap_dir,
                    out_json=tdir / "parity.json",
                )
                steps = _load_steps(cap_dir, 12)
                assert steps[0]["mode"] == "EXTEND" and all(s["mode"] == "DECODE" for s in steps[1:6])
                assert steps[6]["mode"] == "EXTEND" and all(s["mode"] == "DECODE" for s in steps[7:12])

                chunks_a = [parity_res["prompt_a"]] + [[t] for t in parity_res["output_ids_a"][:5]]
                chunks_b = [parity_res["prompt_b"]] + [[t] for t in parity_res["output_ids_b"][:5]]
                ref_a = ref_fn(ckpt_dir, chunks_a, fixed_router_steps=steps[:6])
                ref_b = ref_fn(ckpt_dir, chunks_b, fixed_router_steps=steps[6:12])
                free_a = ref_fn(ckpt_dir, chunks_a)
                free_b = ref_fn(ckpt_dir, chunks_b)
                free_ms = [
                    u.logit_metrics(r, s["logits"])
                    for r, s in zip(free_a["step_logits"] + free_b["step_logits"], steps)
                ]
                free_top1_matches = sum(
                    int(torch.argmax(r.float(), dim=-1).item() == torch.argmax(s["logits"].float(), dim=-1).item())
                    for r, s in zip(free_a["step_logits"] + free_b["step_logits"], steps)
                )

                worst_prefill = {"rel_l2": 0.0, "max_abs": 0.0, "cosine": 1.0, "kl": 0.0}
                worst_decode = {"rel_l2": 0.0, "max_abs": 0.0, "cosine": 1.0, "kl": 0.0}
                total_non_tie = 0
                total_matched = 0
                for req_name, ref_obj, step_slice in (("reqA", ref_a, steps[:6]), ("reqB", ref_b, steps[6:12])):
                    for s_idx, (ref_l, cand_s) in enumerate(zip(ref_obj["step_logits"], step_slice)):
                        m = u.assert_logit_metrics(
                            ref_l, cand_s["logits"], qmode, f"{model_name}/{qmode}/{topo_key}/{req_name}/step{s_idx}"
                        )
                        bucket = worst_prefill if s_idx == 0 else worst_decode
                        bucket["rel_l2"] = max(bucket["rel_l2"], m["rel_l2"])
                        bucket["max_abs"] = max(bucket["max_abs"], m["max_abs"])
                        bucket["cosine"] = min(bucket["cosine"], m["cosine"])
                        bucket["kl"] = max(bucket["kl"], m["kl"])
                        rm = u.assert_frozen_router_nontie_match(
                            router_specs,
                            cand_s["routers"],
                            tie_margin=1e-3,
                            tag=f"{model_name}/{qmode}/{topo_key}/{req_name}/step{s_idx}",
                        )
                        total_non_tie += rm["non_tie_tokens"]
                        total_matched += rm["matched_tokens"]
                assert total_non_tie > 0 and total_matched == total_non_tie, (total_non_tie, total_matched)

                if tp == 1 and ep == 1:
                    tp1_steps = steps
                    vs_tp1 = {"rel_l2": 0.0, "max_abs": 0.0, "cosine": 1.0, "kl": 0.0}
                else:
                    assert tp1_steps is not None
                    vs_tp1 = {"rel_l2": 0.0, "max_abs": 0.0, "cosine": 1.0, "kl": 0.0}
                    for s1, sk in zip(tp1_steps, steps):
                        pm = u.logit_metrics(s1["logits"], sk["logits"])
                        vs_tp1["rel_l2"] = max(vs_tp1["rel_l2"], pm["rel_l2"])
                        vs_tp1["max_abs"] = max(vs_tp1["max_abs"], pm["max_abs"])
                        vs_tp1["cosine"] = min(vs_tp1["cosine"], pm["cosine"])
                        vs_tp1["kl"] = max(vs_tp1["kl"], pm["kl"])

                hl_after_parity = u.verify_hl_smi_clean(mods)

                tp_res = _spawn_worker(
                    role="throughput",
                    model_name=model_name,
                    quant_mode=qmode,
                    tp_size=tp,
                    ep_size=ep,
                    visible_modules=visible,
                    ckpt_dir=ckpt_dir,
                    cache_dir=cache_dir,
                    capture_dir=None,
                    out_json=tdir / "throughput.json",
                )
                hl_after_tp = u.verify_hl_smi_clean(mods)

                rec = {
                    "tp_size": tp,
                    "ep_size": ep,
                    "visible_modules": visible,
                    "prefill_vs_cpu_worst": worst_prefill,
                    "decode_vs_cpu_worst": worst_decode,
                    "free_rollout_diag": {
                        "max_rel_l2": max(m["rel_l2"] for m in free_ms),
                        "max_kl": max(m["kl"] for m in free_ms),
                        "top1_match_steps": free_top1_matches,
                        "total_steps": len(steps),
                    },
                    "router_nontie_tokens": total_non_tie,
                    "router_nontie_matched": total_matched,
                    "vs_tp1_ep1_worst": vs_tp1,
                    "b1_decode": tp_res["b1"],
                    "b16_decode": tp_res["b16"],
                    "timed_compile_deltas": tp_res["timed_compile_deltas"],
                    "hl_smi_after_parity_mib": hl_after_parity,
                    "hl_smi_after_throughput_mib": hl_after_tp,
                }
                summary["models"][model_name][qmode][topo_key] = rec
                print(
                    f"[{model_name}/{qmode}/{topo_key}] prefill={worst_prefill} decode={worst_decode} "
                    f"router={total_matched}/{total_non_tie} vs_tp1={vs_tp1} "
                    f"B1={tp_res['b1']['tok_per_s']:.1f}tok/s "
                    f"B16={tp_res['b16']['tok_per_s']:.1f}tok/s hl={hl_after_tp}",
                    flush=True,
                )

    if args.receipt:
        rpath = Path(args.receipt)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(summary, indent=2))
    print("PHASE6_TP_EP_SERVING_ACCEPTANCE_PASSED", flush=True)


if __name__ == "__main__":
    main()
