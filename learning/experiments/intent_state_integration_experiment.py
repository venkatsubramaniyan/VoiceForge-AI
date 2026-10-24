from voiceforge.conversation import (
    ConversationState,
    ConversationStateMachine,
    IntentSlotManager,
)


def main():
    # Create instances of our existing components
    state_machine = ConversationStateMachine()
    intent_manager = IntentSlotManager()

    # Simulate customer: "I want to renew policy 12345."
    intent_manager.set_intent("renew_policy")
    #intent_manager.set_slot("policy_number", "12345")

    # Identify required information
    required_slots = ["policy_number"]

    missing_slots = intent_manager.get_missing_slots(required_slots)

    print(f"[INTENT] {intent_manager.intent}")
    print(f"[MISSING] {missing_slots}")

    # Decide the next conversation state
    if missing_slots:
        state_machine.transition_to(ConversationState.CLARIFY)
    else:
        state_machine.transition_to(ConversationState.RESOLVE)

    print(f"[FINAL STATE] {state_machine.state.value}")


if __name__ == "__main__":
    main()