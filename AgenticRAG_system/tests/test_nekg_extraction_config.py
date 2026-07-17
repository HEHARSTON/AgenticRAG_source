from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "knowledge_graph"))

from extract_nursing_knowledge import ExtractionClient  # noqa: E402


def test_extraction_client_passes_model_and_temperature() -> None:
    recorded = {}

    class FakeCompletions:
        def create(self, **kwargs):
            recorded.update(kwargs)
            message = SimpleNamespace(content="[]")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = object.__new__(ExtractionClient)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client.system = "system"
    client.temperature = 0.2

    result = client.chat("gpt-5.5", [{"role": "user", "content": "extract"}])

    assert result == "[]"
    assert recorded["model"] == "gpt-5.5"
    assert recorded["temperature"] == 0.2
    assert recorded["messages"][0]["role"] == "system"
