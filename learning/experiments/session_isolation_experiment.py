
import asyncio

from voiceforge.conversation import ConversationState
from voiceforge.sessions import (
    SessionManager,
    generate_session_response,
)


def main():
    manager = SessionManager()

    # 1. Create independent sessions
    manager.create_session("session_A")
    manager.create_session("session_B")

    # 2. Store initial customer messages
    manager.add_message(
        "session_A",
        "user",
        "I want to renew my policy.",
    )
    manager.add_message(
        "session_B",
        "user",
        "I want to check my policy status.",
    )

    # 3. Set customer intents
    manager.set_intent("session_A", "renew_policy")
    manager.set_intent("session_B", "check_policy")

    # 4. Populate available slots
    manager.set_slot(
        "session_A",
        "policy_number",
        "12345",
    )
    manager.set_slot(
        "session_B",
        "policy_number",
        "67890",
    )

    # 5. Evaluate required slots
    manager.evaluate_required_slots(
        "session_A",
        ["policy_number"],
    )
    manager.evaluate_required_slots(
        "session_B",
        ["policy_number", "date_of_birth"],
    )

    # 6. Display states after evaluation
    print("\n[SESSION STATES]")
    print(
        "A:",
        manager.get_session("session_A")["state_machine"].state.value,
    )
    print(
        "B:",
        manager.get_session("session_B")["state_machine"].state.value,
    )

    # 7. Customer B provides missing information
    print("\n[SESSION B - CLARIFICATION]")

    manager.add_message(
        "session_B",
        "assistant",
        "Could you please provide your date of birth?",
    )
    manager.add_message(
        "session_B",
        "user",
        "15 January 1990",
    )
    manager.set_slot(
        "session_B",
        "date_of_birth",
        "1990-01-15",
    )

    # 8. Reevaluate Session B
    manager.evaluate_required_slots(
        "session_B",
        ["policy_number", "date_of_birth"],
    )

    print(
        "[SESSION B FINAL STATE]",
        manager.get_session("session_B")["state_machine"].state.value,
    )

    # 9. Display independent conversation histories
    print("\n[SESSION HISTORIES]")
    print("A:", manager.get_session("session_A")["messages"])
    print("B:", manager.get_session("session_B")["messages"])

    # 10. First LLM response for Session B
    print("\n[FIRST LLM TURN]")

    asyncio.run(
        generate_session_response(manager, "session_B")
    )

    # 11. Customer B asks another question
    manager.add_message(
        "session_B",
        "user",
        "Can you explain my policy benefits?",
    )

    # 12. Second LLM response using updated history
    print("\n[SECOND LLM TURN]")

    asyncio.run(
        generate_session_response(manager, "session_B")
    )

    # 13. Display sessions before updating
    print("\n[BEFORE UPDATE]")
    print("Session A:", manager.get_session("session_A"))
    print("Session B:", manager.get_session("session_B"))

    # 14. Update only Customer A's policy number
    manager.set_slot(
        "session_A",
        "policy_number",
        "99999",
    )

    print("\n[AFTER UPDATE]")
    print("Session A:", manager.get_session("session_A"))
    print("Session B:", manager.get_session("session_B"))

    # 15. Terminate Customer A's session
    manager.end_session("session_A")

    print("\n[REMAINING SESSIONS]")
    print(manager.sessions)


if __name__ == "__main__":
    main()
