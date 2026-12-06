"""Strict architectural boundary and zero-patch hygiene guards for sglang-gaudirt v1.0+."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "sglang_gaudirt"
GAUDIRT_ROOT = REPO_ROOT.parents[1] / "runtimes" / "GaudiRT"


def _iter_pkg_files():
    return sorted(PKG_ROOT.rglob("*.py"))


def _extract_gaudirt_exported_ops() -> set[str]:
    ops: set[str] = set()
    for path in (
        list(GAUDIRT_ROOT.rglob("*.cpp"))
        + list(GAUDIRT_ROOT.rglob("*.cc"))
        + list(GAUDIRT_ROOT.rglob("*.py"))
    ):
        if any(part in (".git", "build", "tests") for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r'm\.def\s*\(\s*"([a-zA-Z0-9_]+)\s*\(', text):
            ops.add(m.group(1))
        for m in re.finditer(r'torch\.library\.custom_op\s*\(\s*"gaudirt::([a-zA-Z0-9_]+)"', text):
            ops.add(m.group(1))
    return ops


def test_zero_upstream_patches_and_no_legacy_directories():
    """Repository must ship zero upstream .patch files, diffusion code, or model-specific forks."""
    assert not (REPO_ROOT / "patches").exists(), "patches/ directory is forbidden in v1.0+"
    assert not list(REPO_ROOT.rglob("*.patch")), "No .patch files allowed in repository"
    assert not (PKG_ROOT / "multimodal_gen").exists(), "multimodal_gen/ belongs in vdiff, not sglang-gaudirt"
    assert not (REPO_ROOT / "gaudirt_models").exists(), "Model forks must not live in sglang-gaudirt"
    for forbidden in ("dsv4_attn.py", "dsv4_ops.py", "ple.py"):
        assert not (PKG_ROOT / forbidden).exists(), f"Legacy model-specific module {forbidden} must not exist"


def test_no_legacy_bridge_imports_anywhere():
    """No file in sglang_gaudirt may import habana_frameworks or gaudi_pytorch_bridge."""
    forbidden = ("habana_frameworks", "gaudi_pytorch_bridge", "PT_HPU_LAZY_MODE")
    for path in _iter_pkg_files():
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token == "PT_HPU_LAZY_MODE" and path.name == "serve.py":
                # serve.py explicitly pops PT_HPU_LAZY_MODE to enforce isolation.
                assert 'os.environ.pop("PT_HPU_LAZY_MODE"' in text
                continue
            assert token not in text, f"Forbidden legacy bridge token {token!r} in {path.name}"


def test_platform_is_strictly_model_agnostic():
    """platform.py must implement only generic SRTPlatform hooks with zero model-specific symbols."""
    text = (PKG_ROOT / "platform.py").read_text(encoding="utf-8").lower()
    forbidden_model_tokens = (
        "dsv4",
        "deepseek",
        "minimax",
        "qwen",
        "llama",
        "gemma",
        "kimi",
        "hunyuan",
        "mhc",
        "engram",
        "ple_embedding",
    )
    for token in forbidden_model_tokens:
        assert token not in text, f"Model-specific token {token!r} leaked into platform.py"


def test_no_retired_sglang_apis():
    """Ensure sglang_gaudirt targets SGLang 1.0+ APIs rather than retired v0.5 APIs."""
    retired = (
        "get_global_server_args",
        "MultiPlatformOp",
        "get_mha_kv_pool_cls",
    )
    for path in _iter_pkg_files():
        text = path.read_text(encoding="utf-8")
        for token in retired:
            assert token not in text, f"Retired SGLang v0.5 API {token!r} found in {path.name}"


def test_every_gaudirt_op_call_exists_in_gaudirt_v11():
    """Bidirectional contract: every torch.ops.gaudirt.<op> referenced must exist in GaudiRT."""
    if not GAUDIRT_ROOT.is_dir():
        return
    exported = _extract_gaudirt_exported_ops()
    assert len(exported) >= 30, f"Unexpectedly few GaudiRT ops found: {len(exported)}"

    used: dict[str, list[str]] = {}
    for path in _iter_pkg_files():
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"torch\.ops\.gaudirt\.([a-zA-Z0-9_]+)", text):
            used.setdefault(m.group(1), []).append(path.name)

    missing = {op: files for op, files in used.items() if op not in exported}
    assert not missing, f"sglang_gaudirt references non-existent GaudiRT ops: {missing}"


def test_all_modules_parse_cleanly():
    """Every Python module in sglang_gaudirt must be valid Python 3.12 syntax."""
    for path in _iter_pkg_files():
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
