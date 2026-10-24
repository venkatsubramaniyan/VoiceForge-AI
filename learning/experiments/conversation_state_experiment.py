from voiceforge.conversation import (
    ConversationState,
    ConversationStateMachine,
)


def main():
    machine = ConversationStateMachine()

    print(f"[INITIAL] {machine.state.value}")

    # Valid transition 1
    machine.transition_to(ConversationState.CLARIFY)

    # Valid transition 2
    machine.transition_to(ConversationState.RESOLVE)

    # Invalid transition
    machine.transition_to(ConversationState.DISCOVER_INTENT)

    print(f"[FINAL] {machine.state.value}")

if __name__ == "__main__":
    main()