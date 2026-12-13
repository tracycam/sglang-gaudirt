# SPDX-License-Identifier: Apache-2.0
import pytest


@pytest.fixture
def router_context():
    pytest.importorskip(
        "sglang.srt.model_executor.runner_backend.base_graph_backend", exc_type=ImportError
    )
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs

    with use_context(create_context(ServerArgs(model_path="dummy"), role="scheduler")):
        yield
