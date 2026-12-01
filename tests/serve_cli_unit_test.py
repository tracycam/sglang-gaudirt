"""Unit tests for the standalone sglang_gaudirt.serve CLI entrypoint."""

import json
import tempfile
from pathlib import Path

from sglang_gaudirt.serve import (
    build_launch_server_argv,
    detect_reasoning_parser,
    detect_tool_call_parser,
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


def main():
    test_parser_detection()
    test_build_argv_auto_and_override()
    print("serve_cli_unit_test passed", flush=True)


if __name__ == "__main__":
    main()
