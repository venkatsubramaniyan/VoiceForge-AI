from unittest.mock import Mock

import pytest

from voiceforge.memory.summary import ConversationSession, ConversationSummaries


@pytest.fixture
def summaries(budget):
    model = Mock()
    model.summarize.return_value = "Customer reported a delayed claim; status update remains pending."
    return ConversationSummaries(model, budget, 160, 32, 2, 100)


def test_short_calls_do_not_summarize(summaries, identity):
    session = ConversationSession(identity, "test-call")
    summaries.append(session, "user", "Please update my claim.")
    assert summaries.compact(session) is False
    summaries.summarizer.summarize.assert_not_called()


def test_incremental_summary_keeps_recent_turns_without_repeating(summaries, identity):
    session = ConversationSession(identity, "test-call")
    for index in range(6):
        summaries.append(session, "user" if index % 2 == 0 else "assistant",
                         f"Turn {index}. " + "Claim follow-up remains pending. " * 7)
    summaries.compact(session)
    assert session.summary
    assert "Turn 5" in session.turns()[-1].content
    assert summaries.budget.json_count(summaries.payload(session)) <= 160
    calls = summaries.summarizer.summarize.call_count
    assert summaries.compact(session) is False
    assert summaries.summarizer.summarize.call_count == calls
    assert calls >= 2
    assert any(call.args[0] for call in summaries.summarizer.summarize.call_args_list[1:])


def test_summary_failure_preserves_history(summaries, identity):
    session = ConversationSession(identity, "test-call")
    summaries.append(session, "user", "Claim delayed. " * 20)
    summaries.append(session, "assistant", "Please follow up. " * 20)
    before = session.turns()
    summaries.summarizer.summarize.side_effect = ConnectionError("outage")
    with pytest.raises(ConnectionError):
        summaries.compact(session)
    assert session.turns() == before and not session.summary


def test_overlong_summary_rejected(summaries, identity):
    session = ConversationSession(identity, "test-call")
    summaries.append(session, "user", "Claim delayed. " * 20)
    summaries.append(session, "assistant", "Please follow up. " * 20)
    summaries.summarizer.summarize.return_value = "word " * 100
    with pytest.raises(ValueError, match="token limit"):
        summaries.compact(session)


def test_turn_limits_and_session_erasure(summaries, identity):
    session = ConversationSession(identity, "test-call")
    with pytest.raises(ValueError, match="Turn exceeds"):
        summaries.append(session, "user", "word " * 200)
    summaries.append(session, "user", "Hello")
    session.clear()
    assert session.turns() == []
    with pytest.raises(RuntimeError):
        summaries.append(session, "user", "Hello")
