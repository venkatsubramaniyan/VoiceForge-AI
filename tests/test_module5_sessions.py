import pytest

from voiceforge.conversation import ConversationState
from voiceforge.sessions import SessionManager, generate_session_response


class ImmediateAdapter:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.received_messages = []

    async def stream_response(self, messages: list[dict[str, str]]):
        self.received_messages.append([message.copy() for message in messages])
        for chunk in self.chunks:
            yield chunk


def test_missing_slots_transition_to_clarify_then_resolve():
    manager = SessionManager()
    manager.create_session("session_A")

    assert manager.evaluate_required_slots(
        "session_A", ["policy_number", "date_of_birth"]
    ) is True
    assert (
        manager.get_session("session_A")["state_machine"].state
        is ConversationState.CLARIFY
    )

    manager.set_slot("session_A", "policy_number", "12345")
    manager.set_slot("session_A", "date_of_birth", "1990-01-15")

    assert manager.evaluate_required_slots(
        "session_A", ["policy_number", "date_of_birth"]
    ) is True
    assert (
        manager.get_session("session_A")["state_machine"].state
        is ConversationState.RESOLVE
    )


def test_sessions_keep_independent_state_intent_slots_and_messages():
    manager = SessionManager()
    manager.create_session("session_A")
    manager.create_session("session_B")

    manager.set_intent("session_A", "renew_policy")
    manager.set_slot("session_A", "policy_number", "12345")
    manager.add_message("session_A", "user", "Renew my policy.")
    manager.transition_state("session_A", ConversationState.CLARIFY)

    session_a = manager.get_session("session_A")
    session_b = manager.get_session("session_B")
    assert session_a["intent"] == "renew_policy"
    assert session_a["slots"] == {"policy_number": "12345"}
    assert session_a["messages"] == [
        {"role": "user", "content": "Renew my policy."}
    ]
    assert session_a["state_machine"].state is ConversationState.CLARIFY
    assert session_b["intent"] is None
    assert session_b["slots"] == {}
    assert session_b["messages"] == []
    assert (
        session_b["state_machine"].state
        is ConversationState.DISCOVER_INTENT
    )


def test_session_termination_removes_only_selected_session(capsys):
    manager = SessionManager()
    manager.create_session("session_A")
    manager.create_session("session_B")

    manager.end_session("session_A")

    assert "session_A" not in manager.sessions
    assert "session_B" in manager.sessions
    assert "[SESSION ENDED] session_A" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_streamed_responses_accumulate_and_later_turn_receives_history():
    manager = SessionManager()
    manager.create_session("session_A")
    manager.add_message("session_A", "user", "First question")
    first_adapter = ImmediateAdapter(["First ", "answer."])

    await generate_session_response(manager, "session_A", first_adapter)

    assert manager.get_session("session_A")["messages"][-1] == {
        "role": "assistant",
        "content": "First answer.",
    }

    manager.add_message("session_A", "user", "Follow-up question")
    second_adapter = ImmediateAdapter(["Second answer."])

    await generate_session_response(manager, "session_A", second_adapter)

    assert second_adapter.received_messages == [[
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "Follow-up question"},
    ]]
    assert manager.get_session("session_A")["messages"][-1] == {
        "role": "assistant",
        "content": "Second answer.",
    }
