from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

import pytest


def test_live_azure_roundtrip_and_isolation(request):
    if not request.config.getoption("--run-memory-live"):
        pytest.skip("Explicit --run-memory-live and operator fixture configuration required")
    from voiceforge.memory.__main__ import OperatorTestIdentity
    from voiceforge.memory.config import MemorySettings
    from voiceforge.memory.runtime import MemoryRuntime, project_root

    identity = OperatorTestIdentity().identity
    if not identity.memory_consent:
        pytest.fail("Test fixture requires explicit memory consent")
    settings = MemorySettings.from_env(project_root())
    event = str(uuid4())
    now = datetime.now(timezone.utc)
    memory_id = None
    with MemoryRuntime(settings) as runtime:
        try:
            memory_id = runtime.memory.remember(
                identity, event_id=event, kind="episode",
                text="Synthetic validation enquiry; no real claim information.",
                topic="validation", now=now, episode_type="previous_call",
            )
            assert runtime.memory.retrieve(identity, "validation enquiry", now).episodes
            other = replace(identity, customer_id=str(uuid4()))
            assert runtime.memory.store.all(other) == []
            assert runtime.model.summarize("", [], 128)
        finally:
            if memory_id is not None:
                runtime.memory.delete(identity, memory_id)
