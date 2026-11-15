"""Phase 6 acceptance test for unmodified upstream Qwen3NextForCausalLM on GaudiRT."""

import argparse
import json
import os
import shutil
import subprocess
import sys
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


def _make_prompt(seed_offset: int, length: int) -> list[int]:
    return [int((13 + (i + 1) * (seed_offset + 7)) % 480 + 16) for i in range(length)]


def _engine_kwargs(ckpt_dir: str, max_running_requests: int = 48) -> dict:
    return dict(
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
        max_mamba_cache_size=64,
        max_running_requests=max_running_requests,
        mem_fraction_static=0.2,
        tp_size=1,
        ep_size=1,
        moe_a2a_backend="none",
        trust_remote_code=False,
    )


def _run_worker(args: argparse.Namespace) -> None:
    u.verify_upstream_model_sha256()
    u.verify_legacy_bridge_clean()

    if args.worker_role == "op_audit":
        steps = _load_steps(Path(args.capture_dir), 12)
        frozen_inputs = [steps[0]["routers"][0]["mlp_in"], steps[1]["routers"][0]["mlp_in"]]
        op_rep = u.audit_frozen_checkpoint_operators(args.ckpt_dir, args.quant_mode, frozen_inputs)
        Path(args.worker_out).write_text(json.dumps(op_rep, indent=2))
        return

    if args.worker_role not in ("cold_acc", "warm_det", "sentinel"):
        raise ValueError(f"Unknown worker_role={args.worker_role!r}")

    from sglang.srt.entrypoints.engine import Engine

    engine = Engine(**_engine_kwargs(args.ckpt_dir, max_running_requests=48))
    result: dict = {"worker_role": args.worker_role, "quant_mode": args.quant_mode}
    try:
        if args.worker_role in ("cold_acc", "warm_det"):
            prompt_a = _make_prompt(11, 17)
            prompt_b = _make_prompt(29, 35)
            sp = {"temperature": 0.0, "max_new_tokens": 6, "ignore_eos": True}
            cap_dir = Path(args.capture_dir)
            (cap_dir / "armed").write_text("1")
            out_a = engine.generate(input_ids=prompt_a, sampling_params=sp)
            out_b = engine.generate(input_ids=prompt_b, sampling_params=sp)
            (cap_dir / "frozen").write_text("1")
            ids_a = [int(x) for x in out_a["output_ids"]]
            ids_b = [int(x) for x in out_b["output_ids"]]
            assert len(ids_a) == 6 and len(ids_b) == 6, (len(ids_a), len(ids_b))
            stats = u.extract_phase6_state(engine, 1)[0]["recipe_cache_stats"]
            if args.worker_role == "warm_det":
                assert int(stats[1]) == 0, f"Warm run compiled {stats[1]} new recipes: {stats}"
            result.update(
                {
                    "prompt_a": prompt_a,
                    "prompt_b": prompt_b,
                    "output_ids_a": ids_a,
                    "output_ids_b": ids_b,
                    "recipe_cache_stats": [int(x) for x in stats],
                }
            )
        else:
            pre = u.extract_phase6_state(engine, 1)[0]
            assert pre["kv_sentinel_max_abs"] == 0.0
            assert pre["mamba_conv_sentinel_max_abs"] == 0.0
            assert pre["mamba_temp_sentinel_max_abs"] == 0.0

            sp_long = {"temperature": 0.0, "max_new_tokens": 132, "ignore_eos": True}
            batch_sizes = (1, 8, 16)
            batch_summary = []
            for bs in batch_sizes:
                prompts = [_make_prompt(100 + bs * 17 + i, 12 + (i % 9)) for i in range(bs)]
                inp = prompts[0] if bs == 1 else prompts
                outs = engine.generate(input_ids=inp, sampling_params=sp_long)
                out_list = [outs] if bs == 1 else outs
                assert len(out_list) == bs
                for item in out_list:
                    assert len(item["output_ids"]) == 132, f"Expected 132 decode steps, got {len(item['output_ids'])}"
                batch_summary.append({"batch_size": bs, "steps": 132})

            post = u.extract_phase6_state(engine, 1)[0]
            assert post["kv_sentinel_max_abs"] == 0.0, f"KV sentinel corrupted: {post}"
            assert post["mamba_conv_sentinel_max_abs"] == 0.0, f"Mamba conv sentinel corrupted: {post}"
            assert post["mamba_temp_sentinel_max_abs"] == 0.0, f"Mamba temporal sentinel corrupted: {post}"
            result.update(
                {
                    "batches": batch_summary,
                    "kv_sentinel_max_abs": float(post["kv_sentinel_max_abs"]),
                    "kv_untouched_rows_count": int(post["kv_untouched_rows_count"]),
                    "mamba_conv_sentinel_max_abs": float(post["mamba_conv_sentinel_max_abs"]),
                    "mamba_temp_sentinel_max_abs": float(post["mamba_temp_sentinel_max_abs"]),
                    "mamba_untouched_slots_count": int(post["mamba_untouched_slots_count"]),
                    "recipe_cache_stats": [int(x) for x in post["recipe_cache_stats"]],
                }
            )
    finally:
        u.audit_and_shutdown_engine(engine)

    Path(args.worker_out).write_text(json.dumps(result, indent=2))


def _spawn_worker(
    *,
    role: str,
    quant_mode: str,
    ckpt_dir: Path,
    cache_dir: Path,
    capture_dir: Path | None,
    out_json: Path,
) -> dict:
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["SGLANG_PLATFORM"] = "gaudirt"
    env["GAUDIRT_RECIPE_CACHE"] = str(cache_dir)
    env["GAUDIRT_PHASE6_WORKER_ROLE"] = role
    if capture_dir is not None:
        env["GAUDIRT_PHASE6_CAPTURE_DIR"] = str(capture_dir)
    else:
        env.pop("GAUDIRT_PHASE6_CAPTURE_DIR", None)
    if role == "sentinel":
        env["GAUDIRT_SENTINEL_MODE"] = "stamp_and_verify"
    else:
        env.pop("GAUDIRT_SENTINEL_MODE", None)
    env.pop("PT_HPU_LAZY_MODE", None)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-role",
        role,
        "--quant-mode",
        quant_mode,
        "--ckpt-dir",
        str(ckpt_dir),
        "--worker-out",
        str(out_json),
    ]
    if capture_dir is not None:
        cmd.extend(["--capture-dir", str(capture_dir)])

    proc = subprocess.run(cmd, env=env, text=True)
    assert proc.returncode == 0, f"Worker {role} ({quant_mode}) failed with rc={proc.returncode}"
    return json.loads(out_json.read_text())


def _load_steps(capture_dir: Path, expected_count: int) -> list[dict]:
    files = sorted(capture_dir.glob("step_*.pt"))
    assert len(files) == expected_count, f"Expected {expected_count} steps in {capture_dir}, got {len(files)}"
    return [torch.load(p, map_location="cpu", weights_only=True) for p in files]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant-modes", nargs="+", default=["bf16", "fp8", "mxfp4"])
    parser.add_argument("--work-dir", default="/tmp/phase6_qwen3_next")
    parser.add_argument("--receipt", default="")
    parser.add_argument("--worker-role", default="")
    parser.add_argument("--quant-mode", default="")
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

    summary = {"model": "Qwen3NextForCausalLM", "upstream_sha256": sha_audit, "quant_modes": {}}
    for qmode in args.quant_modes:
        qdir = work_dir / qmode
        ckpt_dir = u.build_qwen3_next_checkpoint(qdir / "ckpt", qmode)
        cache_dir = qdir / "recipe_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cold_cap = qdir / "cold_cap"
        warm_cap = qdir / "warm_cap"

        cold_res = _spawn_worker(
            role="cold_acc",
            quant_mode=qmode,
            ckpt_dir=ckpt_dir,
            cache_dir=cache_dir,
            capture_dir=cold_cap,
            out_json=qdir / "cold.json",
        )
        cold_steps = _load_steps(cold_cap, 12)
        assert cold_steps[0]["mode"] == "EXTEND" and all(s["mode"] == "DECODE" for s in cold_steps[1:6])
        assert cold_steps[6]["mode"] == "EXTEND" and all(s["mode"] == "DECODE" for s in cold_steps[7:12])

        chunks_a = [cold_res["prompt_a"]] + [[t] for t in cold_res["output_ids_a"][:5]]
        chunks_b = [cold_res["prompt_b"]] + [[t] for t in cold_res["output_ids_b"][:5]]
        ref_a = u.qwen3_next_cpu_ref(ckpt_dir, chunks_a, fixed_router_steps=cold_steps[:6])
        ref_b = u.qwen3_next_cpu_ref(ckpt_dir, chunks_b, fixed_router_steps=cold_steps[6:12])
        free_a = u.qwen3_next_cpu_ref(ckpt_dir, chunks_a)
        free_b = u.qwen3_next_cpu_ref(ckpt_dir, chunks_b)
        free_ms = [
            u.logit_metrics(r, s["logits"])
            for r, s in zip(free_a["step_logits"] + free_b["step_logits"], cold_steps)
        ]
        free_top1_matches = sum(
            int(torch.argmax(r.float(), dim=-1).item() == torch.argmax(s["logits"].float(), dim=-1).item())
            for r, s in zip(free_a["step_logits"] + free_b["step_logits"], cold_steps)
        )
        router_specs = u.load_frozen_router_specs(ckpt_dir)

        worst_prefill = {"rel_l2": 0.0, "max_abs": 0.0, "cosine": 1.0, "kl": 0.0}
        worst_decode = {"rel_l2": 0.0, "max_abs": 0.0, "cosine": 1.0, "kl": 0.0}
        total_non_tie = 0
        total_matched = 0
        for req_name, ref_obj, step_slice in (("reqA", ref_a, cold_steps[:6]), ("reqB", ref_b, cold_steps[6:12])):
            for s_idx, (ref_l, cand_s) in enumerate(zip(ref_obj["step_logits"], step_slice)):
                m = u.assert_logit_metrics(ref_l, cand_s["logits"], qmode, f"qwen3_next/{qmode}/{req_name}/step{s_idx}")
                bucket = worst_prefill if s_idx == 0 else worst_decode
                bucket["rel_l2"] = max(bucket["rel_l2"], m["rel_l2"])
                bucket["max_abs"] = max(bucket["max_abs"], m["max_abs"])
                bucket["cosine"] = min(bucket["cosine"], m["cosine"])
                bucket["kl"] = max(bucket["kl"], m["kl"])
                rm = u.assert_frozen_router_nontie_match(
                    router_specs, cand_s["routers"], tie_margin=1e-3, tag=f"qwen3_next/{qmode}/{req_name}/step{s_idx}"
                )
                total_non_tie += rm["non_tie_tokens"]
                total_matched += rm["matched_tokens"]
        assert total_non_tie > 0 and total_matched == total_non_tie, (total_non_tie, total_matched)

        warm_res = _spawn_worker(
            role="warm_det",
            quant_mode=qmode,
            ckpt_dir=ckpt_dir,
            cache_dir=cache_dir,
            capture_dir=warm_cap,
            out_json=qdir / "warm.json",
        )
        assert warm_res["output_ids_a"] == cold_res["output_ids_a"], "Warm greedy mismatch reqA"
        assert warm_res["output_ids_b"] == cold_res["output_ids_b"], "Warm greedy mismatch reqB"
        warm_steps = _load_steps(warm_cap, 12)
        cold_warm_max_abs = 0.0
        for i, (cs, ws) in enumerate(zip(cold_steps, warm_steps)):
            diff = float((cs["logits"].float() - ws["logits"].float()).abs().max().item())
            assert diff == 0.0, f"Warm step {i} drift: max_abs={diff}"
            cold_warm_max_abs = max(cold_warm_max_abs, diff)

        sent_res = _spawn_worker(
            role="sentinel",
            quant_mode=qmode,
            ckpt_dir=ckpt_dir,
            cache_dir=cache_dir,
            capture_dir=None,
            out_json=qdir / "sentinel.json",
        )
        op_audit_res = _spawn_worker(
            role="op_audit",
            quant_mode=qmode,
            ckpt_dir=ckpt_dir,
            cache_dir=cache_dir,
            capture_dir=cold_cap,
            out_json=qdir / "op_audit.json",
        )
        hl_used = u.verify_hl_smi_clean([0])
        q_report = {
            "prefill_worst": worst_prefill,
            "decode_worst": worst_decode,
            "free_rollout_diag": {
                "max_rel_l2": max(m["rel_l2"] for m in free_ms),
                "max_kl": max(m["kl"] for m in free_ms),
                "top1_match_steps": free_top1_matches,
                "total_steps": len(cold_steps),
            },
            "frozen_operator_audit": op_audit_res,
            "router_nontie_tokens": total_non_tie,
            "router_nontie_matched": total_matched,
            "warm_recompiles": int(warm_res["recipe_cache_stats"][1]),
            "warm_cold_max_abs": cold_warm_max_abs,
            "sentinel": {
                "kv_sentinel_max_abs": sent_res["kv_sentinel_max_abs"],
                "kv_untouched_rows_count": sent_res["kv_untouched_rows_count"],
                "mamba_conv_sentinel_max_abs": sent_res["mamba_conv_sentinel_max_abs"],
                "mamba_temp_sentinel_max_abs": sent_res["mamba_temp_sentinel_max_abs"],
                "mamba_untouched_slots_count": sent_res["mamba_untouched_slots_count"],
            },
            "hl_smi_used_mib": hl_used,
        }
        if qmode == "fp8":
            diag_a = u.qwen3_next_cpu_ref(
                ckpt_dir,
                chunks_a,
                unquant_act_diag=True,
                fixed_router_steps=cold_steps[:6],
            )
            diag_b = u.qwen3_next_cpu_ref(
                ckpt_dir,
                chunks_b,
                unquant_act_diag=True,
                fixed_router_steps=cold_steps[6:12],
            )
            diag_ms = [
                u.logit_metrics(r, s["logits"])
                for r, s in zip(diag_a["step_logits"] + diag_b["step_logits"], cold_steps)
            ]
            q_report["unquant_act_cross_contract_diag"] = {
                "max_rel_l2": max(m["rel_l2"] for m in diag_ms),
                "max_kl": max(m["kl"] for m in diag_ms),
            }
        summary["quant_modes"][qmode] = q_report
        print(
            f"[Qwen3Next {qmode}] prefill={worst_prefill} decode={worst_decode} "
            f"op_audit={op_audit_res} router={total_matched}/{total_non_tie} "
            f"warm_recomp={warm_res['recipe_cache_stats'][1]} "
            f"cold_warm_diff={cold_warm_max_abs} kv_diff={sent_res['kv_sentinel_max_abs']} "
            f"mamba_conv_diff={sent_res['mamba_conv_sentinel_max_abs']} "
            f"mamba_temp_diff={sent_res['mamba_temp_sentinel_max_abs']} hl_smi={hl_used}",
            flush=True,
        )

    if args.receipt:
        rpath = Path(args.receipt)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(summary, indent=2))
    print("PHASE6_QWEN3_NEXT_ACCEPTANCE_PASSED", flush=True)


if __name__ == "__main__":
    main()
