from voiceforge.conversation import (
    ConversationManager,
    ConversationState,
    ConversationStateMachine,
    IntentSlotManager,
)


def test_conversation_history_operations_return_a_separate_list():
    manager = ConversationManager()
    manager.add_message("user", "Hello")
    history = manager.get_history()

    history.append({"role": "assistant", "content": "Hi"})

    assert manager.get_history() == [{"role": "user", "content": "Hello"}]


def test_state_machine_accepts_valid_transitions():
    machine = ConversationStateMachine()

    assert machine.transition_to(ConversationState.CLARIFY) is True
    assert machine.state is ConversationState.CLARIFY
    assert machine.transition_to(ConversationState.RESOLVE) is True
    assert machine.state is ConversationState.RESOLVE


def test_state_machine_rejects_invalid_transitions_without_changing_state():
    machine = ConversationStateMachine()

    assert machine.transition_to(ConversationState.RESOLVE) is True
    assert machine.transition_to(ConversationState.DISCOVER_INTENT) is False
    assert machine.state is ConversationState.RESOLVE
    assert machine.transition_to(ConversationState.CLARIFY) is False
    assert machine.state is ConversationState.RESOLVE


def test_intent_slot_manager_reports_missing_and_filled_slots():
    manager = IntentSlotManager()
    manager.set_intent("renew_policy")

    assert manager.intent == "renew_policy"
    assert manager.get_missing_slots(["policy_number", "date_of_birth"]) == [
        "policy_number",
        "date_of_birth",
    ]

    manager.set_slot("policy_number", "12345")
    assert manager.get_missing_slots(["policy_number", "date_of_birth"]) == [
        "date_of_birth"
    ]
