"""Unit tests for the standalone sglang_gaudirt.serve CLI entrypoint."""

import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import pytest

from sglang_gaudirt import serve
from sglang_gaudirt.serve import (
    apply_api_key_fallback,
    build_launch_server_argv,
    consume_api_key_env,
    detect_reasoning_parser,
    detect_tool_call_parser,
    parse_prewarm_argv,
)


def test_parser_detection():
    qwen35_tpl = "<|im_start|>assistant\n<think>\n...\n</think>\n<tool_call><function=foo><parameter=x>1</parameter></function></tool_call>"
    assert detect_tool_call_parser(qwen35_tpl) == "qwen3_coder"
    assert detect_reasoning_parser(qwen35_tpl) == "qwen3"

    qwen25_tpl = "<|im_start|>assistant\n<tool_call>{}</tool_call>"
    assert detect_tool_call_parser(qwen25_tpl) == "qwen25"
    assert detect_reasoning_parser(qwen25_tpl) is None

    r1_tpl = "<think>reason</think>answer"
    assert detect_tool_call_parser(r1_tpl) is None
    assert detect_reasoning_parser(r1_tpl) == "deepseek-r1"


def test_build_argv_auto_and_override():
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp)
        (model_dir / "chat_template.jinja").write_text(
            "<|im_start|>assistant\n<think>\n</think>\n<function=f><parameter=a></parameter></function>",
            encoding="utf-8",
        )
        out = build_launch_server_argv(["--model-path", str(model_dir), "--port", "8000"])
        assert "--device" in out and out[out.index("--device") + 1] == "gaudirt"
        assert "--tool-call-parser" in out and out[out.index("--tool-call-parser") + 1] == "qwen3_coder"
        assert "--reasoning-parser" in out and out[out.index("--reasoning-parser") + 1] == "qwen3"
        assert "--disable-overlap-schedule" not in out
        assert "--skip-server-warmup" in out
        assert "--enable-cache-report" in out

        # Explicit "none" disables auto-detection; explicit overrides are preserved.
        out2 = build_launch_server_argv([
            "--model-path", str(model_dir),
            "--tool-call-parser", "none",
            "--reasoning-parser=none",
            "--chunked-prefill-size", "4096",
        ])
        assert "--tool-call-parser" not in out2
        assert "--reasoning-parser" not in out2
        assert out2[out2.index("--chunked-prefill-size") + 1] == "4096"

        # tokenizer_config.json fallback works when chat_template.jinja is absent.
        (model_dir / "chat_template.jinja").unlink()
        (model_dir / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": "<|im_start|><tool_call>"}),
            encoding="utf-8",
        )
        out3 = build_launch_server_argv(["--model-path", str(model_dir)])
        assert out3[out3.index("--tool-call-parser") + 1] == "qwen25"
        assert "--reasoning-parser" not in out3


def test_api_key_env_helpers():
    env = {"SGLANG_API_KEY": "  secret-token-123  ", "OTHER": "keep"}
    key = consume_api_key_env(env)
    assert key == "secret-token-123"
    assert "SGLANG_API_KEY" not in env
    assert env["OTHER"] == "keep"

    blank_env = {"SGLANG_API_KEY": "   "}
    assert consume_api_key_env(blank_env) is None
    assert "SGLANG_API_KEY" not in blank_env

    args_empty = types.SimpleNamespace(api_key=None)
    apply_api_key_fallback(args_empty, "secret-token-123")
    assert args_empty.api_key == "secret-token-123"

    # Explicit CLI --api-key takes precedence over SGLANG_API_KEY.
    args_cli = types.SimpleNamespace(api_key="cli-key")
    apply_api_key_fallback(args_cli, "env-key")
    assert args_cli.api_key == "cli-key"


def _make_fake_sglang_modules(captured: dict):
    sglang_mod = types.ModuleType("sglang")
    launch_mod = types.ModuleType("sglang.launch_server")
    srt_mod = types.ModuleType("sglang.srt")
    plugins_mod = types.ModuleType("sglang.srt.plugins")
    server_args_mod = types.ModuleType("sglang.srt.server_args")
    utils_mod = types.ModuleType("sglang.srt.utils")
    entrypoints_mod = types.ModuleType("sglang.srt.entrypoints")
    engine_mod = types.ModuleType("sglang.srt.entrypoints.engine")

    def prepare_server_args(argv):
        captured["argv"] = list(argv)
        captured["env_in_prepare"] = os.environ.get("SGLANG_API_KEY")
        cli_key = None
        if "--api-key" in argv:
            cli_key = argv[argv.index("--api-key") + 1]
        return types.SimpleNamespace(api_key=cli_key)

    def run_server(server_args):
        captured["server_args"] = server_args
        captured["env_in_run_server"] = os.environ.get("SGLANG_API_KEY")

    class FakeEngine:
        def __init__(self, server_args):
            captured["prewarm_server_args"] = server_args
            captured["prewarm_calls"] = []
            captured["prewarm_shutdown"] = False

        def generate(self, input_ids, sampling_params):
            captured["prewarm_calls"].append((input_ids, sampling_params))
            return {"output_ids": [1] * sampling_params["max_new_tokens"]}

        def shutdown(self):
            captured["prewarm_shutdown"] = True

    plugins_mod.load_plugins = lambda: None
    server_args_mod.prepare_server_args = prepare_server_args
    launch_mod.run_server = run_server
    utils_mod.kill_process_tree = lambda pid, include_parent=False: captured.setdefault("killed", True)
    engine_mod.Engine = FakeEngine

    return {
        "sglang": sglang_mod,
        "sglang.launch_server": launch_mod,
        "sglang.srt": srt_mod,
        "sglang.srt.plugins": plugins_mod,
        "sglang.srt.server_args": server_args_mod,
        "sglang.srt.utils": utils_mod,
        "sglang.srt.entrypoints": entrypoints_mod,
        "sglang.srt.entrypoints.engine": engine_mod,
    }


def test_main_consumes_sglang_api_key_without_cmdline_or_env_leak():
    captured: dict = {}
    fake_mods = _make_fake_sglang_modules(captured)
    with mock.patch.dict(sys.modules, fake_mods), mock.patch.dict(
        os.environ, {"SGLANG_API_KEY": "top-secret-key"}, clear=False
    ):
        rc = serve.main(["--model-path", "/nonexistent/model", "--port", "8000"])
        assert rc == 0
        assert "SGLANG_API_KEY" not in os.environ
        assert captured["env_in_prepare"] is None
        assert captured["env_in_run_server"] is None
        assert "--api-key" not in captured["argv"]
        assert "top-secret-key" not in " ".join(captured["argv"])
        assert captured["server_args"].api_key == "top-secret-key"

    # Explicit CLI --api-key wins, while SGLANG_API_KEY is still removed from os.environ.
    captured2: dict = {}
    fake_mods2 = _make_fake_sglang_modules(captured2)
    with mock.patch.dict(sys.modules, fake_mods2), mock.patch.dict(
        os.environ, {"SGLANG_API_KEY": "env-ignored-key"}, clear=False
    ):
        rc = serve.main(["--model-path", "/nonexistent/model", "--api-key", "cli-explicit-key"])
        assert rc == 0
        assert "SGLANG_API_KEY" not in os.environ
        assert captured2["server_args"].api_key == "cli-explicit-key"


def test_prewarm_parsing_and_execution():
    plens, batches, steps, rest = parse_prewarm_argv([
        "--model-path", "/tmp/m",
        "--prewarm-prompt-lens", "32,128",
        "--prewarm-batches=1,2",
        "--prewarm-decode-steps", "3",
        "--tp-size", "4",
    ])
    assert plens == [32, 128]
    assert batches == [1, 2]
    assert steps == 3
    assert rest == ["--model-path", "/tmp/m", "--tp-size", "4"]

    with pytest.raises(ValueError):
        parse_prewarm_argv(["--prewarm-prompt-lens", "0,64"])
    with pytest.raises(ValueError):
        parse_prewarm_argv(["--prewarm-decode-steps", "abc"])

    # Fail-fast when GAUDIRT_RECIPE_CACHE is unset.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GAUDIRT_RECIPE_CACHE", None)
        with pytest.raises(RuntimeError, match="GAUDIRT_RECIPE_CACHE"):
            serve.main(["prewarm", "--model-path", "/nonexistent/model"])

    # Mocked prewarm compiles requested prompt lengths + batch sizes and shuts down cleanly.
    captured: dict = {}
    fake_mods = _make_fake_sglang_modules(captured)
    with mock.patch.dict(sys.modules, fake_mods), mock.patch.dict(
        os.environ, {"GAUDIRT_RECIPE_CACHE": "/tmp/fake_cache", "SGLANG_API_KEY": "drop-me"}, clear=False
    ):
        rc = serve.main([
            "prewarm",
            "--model-path", "/nonexistent/model",
            "--prewarm-prompt-lens", "16,64",
            "--prewarm-batches", "1,2",
            "--prewarm-decode-steps", "2",
        ])
        assert rc == 0
        assert "SGLANG_API_KEY" not in os.environ
        assert captured["prewarm_shutdown"] is True
        # 2 prompt-len calls (16, 64) + 1 batched call (batch=2 of len 16)
        assert len(captured["prewarm_calls"]) == 3
        assert len(captured["prewarm_calls"][0][0]) == 16
        assert len(captured["prewarm_calls"][1][0]) == 64
        assert len(captured["prewarm_calls"][2][0]) == 2
        assert len(captured["prewarm_calls"][2][0][0]) == 16


def main():
    test_parser_detection()
    test_build_argv_auto_and_override()
    test_api_key_env_helpers()
    test_main_consumes_sglang_api_key_without_cmdline_or_env_leak()
    test_prewarm_parsing_and_execution()
    print("serve_cli_unit_test passed", flush=True)


if __name__ == "__main__":
    main()
