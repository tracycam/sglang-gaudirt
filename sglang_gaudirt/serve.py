"""Standalone CLI server entrypoint for SGLang on GaudiRT.

Pure inference engine entrypoint with zero control-plane coupling:
- Enforces GaudiRT runtime invariants (TORCH_DEVICE_BACKEND_AUTOLOAD=0, zero legacy bridge).
- Auto-detects standard SGLang --tool-call-parser and --reasoning-parser from the model's
  chat_template when omitted or set to "auto".
- Applies GaudiRT-safe defaults only for flags not explicitly specified by the caller,
  then delegates directly to upstream ``sglang.launch_server``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def load_model_chat_template(model_path: str | None) -> str | None:
    """Read a local model's Jinja chat_template without loading weights or tokenizers."""
    if not model_path:
        return None
    root = Path(model_path)
    if not root.is_dir():
        return None
    jinja_file = root / "chat_template.jinja"
    if jinja_file.is_file():
        try:
            text = jinja_file.read_text(encoding="utf-8")
            if text.strip():
                return text
        except OSError:
            pass
    tok_cfg = root / "tokenizer_config.json"
    if tok_cfg.is_file():
        try:
            data = json.loads(tok_cfg.read_text(encoding="utf-8"))
            tpl = data.get("chat_template")
            if isinstance(tpl, str) and tpl.strip():
                return tpl
            if isinstance(tpl, list):
                for item in tpl:
                    if isinstance(item, dict) and isinstance(item.get("template"), str):
                        return item["template"]
        except (OSError, ValueError):
            pass
    return None


def detect_tool_call_parser(chat_template: str | None) -> str | None:
    """Auto-detect the upstream SGLang tool_call_parser from a chat template."""
    if not isinstance(chat_template, str) or not chat_template:
        return None
    if "<function=" in chat_template and "<parameter=" in chat_template:
        return "qwen3_coder"
    if "<tool_call>" in chat_template:
        return "qwen25"
    if "<｜tool▁calls▁begin｜>" in chat_template:
        return "deepseekv3"
    if "[TOOL_CALLS]" in chat_template:
        return "mistral"
    if "<|python_tag|>" in chat_template:
        return "llama3"
    return None


def detect_reasoning_parser(chat_template: str | None) -> str | None:
    """Auto-detect the upstream SGLang reasoning_parser from a chat template."""
    if not isinstance(chat_template, str) or not chat_template:
        return None
    if "<think>" in chat_template and "</think>" in chat_template:
        if "<|im_start|>" in chat_template:
            return "qwen3"
        return "deepseek-r1"
    return None


def _find_flag_value(argv: list[str], *names: str) -> tuple[int | None, str | None]:
    for idx, tok in enumerate(argv):
        for name in names:
            if tok == name:
                val = argv[idx + 1] if idx + 1 < len(argv) else None
                return idx, val
            if tok.startswith(name + "="):
                return idx, tok.split("=", 1)[1]
    return None, None


def _has_flag(argv: list[str], *names: str) -> bool:
    idx, _ = _find_flag_value(argv, *names)
    return idx is not None


def _remove_flag(argv: list[str], *names: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        matched_eq = any(tok.startswith(n + "=") for n in names)
        matched_exact = tok in names
        if matched_eq:
            i += 1
            continue
        if matched_exact:
            i += 2 if i + 1 < len(argv) else 1
            continue
        out.append(tok)
        i += 1
    return out


def build_launch_server_argv(raw_argv: list[str]) -> list[str]:
    """Normalize CLI flags for upstream sglang.launch_server on GaudiRT."""
    argv = list(raw_argv)
    _, model_path = _find_flag_value(argv, "--model-path", "--model")
    chat_template = load_model_chat_template(model_path)

    # Resolve --tool-call-parser (default: auto-detect; "none" disables).
    tc_idx, tc_val = _find_flag_value(argv, "--tool-call-parser")
    if tc_idx is None or (tc_val or "").strip().lower() == "auto":
        argv = _remove_flag(argv, "--tool-call-parser")
        detected_tc = detect_tool_call_parser(chat_template)
        if detected_tc:
            argv.extend(["--tool-call-parser", detected_tc])
    elif (tc_val or "").strip().lower() == "none":
        argv = _remove_flag(argv, "--tool-call-parser")

    # Resolve --reasoning-parser (default: auto-detect; "none" disables).
    rp_idx, rp_val = _find_flag_value(argv, "--reasoning-parser")
    if rp_idx is None or (rp_val or "").strip().lower() == "auto":
        argv = _remove_flag(argv, "--reasoning-parser")
        detected_rp = detect_reasoning_parser(chat_template)
        if detected_rp:
            argv.extend(["--reasoning-parser", detected_rp])
    elif (rp_val or "").strip().lower() == "none":
        argv = _remove_flag(argv, "--reasoning-parser")

    # GaudiRT-safe defaults for flags not explicitly set by the caller.
    value_defaults = (
        ("--device", "gaudirt"),
        ("--dtype", "bfloat16"),
        ("--page-size", "1"),
        ("--chunked-prefill-size", "2048"),
        ("--model-loader-extra-config", '{"enable_multithread_load":false}'),
    )
    for flag, default_val in value_defaults:
        if not _has_flag(argv, flag):
            argv.extend([flag, default_val])

    bool_defaults = (
        "--disable-overlap-schedule",
        "--skip-server-warmup",
        "--enable-cache-report",
    )
    for flag in bool_defaults:
        if not _has_flag(argv, flag):
            argv.append(flag)

    return argv


def _configure_runtime_env() -> None:
    os.environ.pop("PT_HPU_LAZY_MODE", None)
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["SGLANG_PLATFORM"] = "gaudirt"
    os.environ.setdefault("SGLANG_EAGER_INPUT_NO_COPY", "1")
    # Keep GET /health lightweight so external health probes never block behind long prefills.
    os.environ.setdefault("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "0")
    # Disable NVIDIA/CUDA crash-dump sleeps on Gaudi2 so SIGTERM exits promptly.
    os.environ.setdefault("SGLANG_PYSPY_DUMP_BEFORE_CRASH", "0")
    os.environ.setdefault("SGLANG_CUDA_COREDUMP_BEFORE_CRASH", "0")
    mod_id = os.environ.get("GAUDIRT_MODULE_ID", "").strip()
    if mod_id and not os.environ.get("HABANA_VISIBLE_MODULES", "").strip():
        os.environ["HABANA_VISIBLE_MODULES"] = mod_id


def main(raw_argv: list[str] | None = None) -> int:
    _configure_runtime_env()
    argv = build_launch_server_argv(sys.argv[1:] if raw_argv is None else list(raw_argv))

    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    server_args = prepare_server_args(argv)
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
