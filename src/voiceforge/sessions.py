from voiceforge.conversation import (
    ConversationState,
    ConversationStateMachine,
    find_missing_slots,
)
from voiceforge.llm import LLMStreamingAdapter, SimulatedLLMAdapter


class SessionManager:
    def __init__(self):
        self.sessions = {}

    def create_session(self, session_id: str):
        self.sessions[session_id] = {
            "intent": None,
            "slots": {},
            "messages": [],
            "state_machine": ConversationStateMachine(),
        }

    def set_intent(self, session_id: str, intent: str):
        self.sessions[session_id]["intent"] = intent

    def set_slot(self, session_id: str, name: str, value: str):
        self.sessions[session_id]["slots"][name] = value

    def add_message(self, session_id: str, role: str, content: str):
        self.sessions[session_id]["messages"].append({
            "role": role,
            "content": content,
        })

    def transition_state(
        self,
        session_id: str,
        new_state: ConversationState,
    ):
        state_machine = self.sessions[session_id]["state_machine"]
        return state_machine.transition_to(new_state)

    def evaluate_required_slots(
        self,
        session_id: str,
        required_slots: list[str],
    ):
        session = self.sessions[session_id]

        missing_slots = find_missing_slots(
            session["slots"],
            required_slots,
        )

        print(f"[{session_id}] Missing slots: {missing_slots}")

        if missing_slots:
            return self.transition_state(
                session_id,
                ConversationState.CLARIFY,
            )

        return self.transition_state(
            session_id,
            ConversationState.RESOLVE,
        )

    def get_session(self, session_id: str):
        return self.sessions[session_id]

    def end_session(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]
            print(f"[SESSION ENDED] {session_id}")


async def generate_session_response(
    manager: SessionManager,
    session_id: str,
    adapter: LLMStreamingAdapter | None = None,
):
    # Retrieve only this customer's conversation history
    session = manager.get_session(session_id)
    messages = session["messages"].copy()

    print(f"\n[LLM CONTEXT - {session_id}]")
    print(f"Messages sent: {len(messages)}")

    for message in messages:
        print(f"{message['role']}: {message['content']}")

    if adapter is None:
        adapter = SimulatedLLMAdapter()

    # Collect chunks while streaming
    response_chunks = []

    async for chunk in adapter.stream_response(messages):
        print(f"[LLM - {session_id}] {chunk}")
        response_chunks.append(chunk)

    # Combine streamed chunks into one response
    complete_response = "".join(response_chunks)

    # Save the response to the correct session
    manager.add_message(
        session_id,
        "assistant",
        complete_response,
    )

    print(
        f"[SAVED RESPONSE - {session_id}]",
        complete_response,
    )
    print(
        "[UPDATED MESSAGE COUNT]",
        len(manager.get_session(session_id)["messages"]),
    )
