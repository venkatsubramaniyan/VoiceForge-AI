from enum import Enum


def find_missing_slots(
    slots: dict[str, str],
    required_slots: list[str],
):
    return [
        slot
        for slot in required_slots
        if not slots.get(slot)
    ]


class ConversationManager:
    def __init__(self):
        self.messages = []

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content,
        })

    def get_history(self):
        return self.messages.copy()


class ConversationState(Enum):
    DISCOVER_INTENT = "discover_intent"
    CLARIFY = "clarify"
    RESOLVE = "resolve"


class ConversationStateMachine:
    ALLOWED_TRANSITIONS = {
        ConversationState.DISCOVER_INTENT: {
            ConversationState.CLARIFY,
            ConversationState.RESOLVE,
        },
        ConversationState.CLARIFY: {
            ConversationState.RESOLVE,
        },
        ConversationState.RESOLVE: set(),
    }

    def __init__(self):
        self.state = ConversationState.DISCOVER_INTENT

    def transition_to(self, new_state: ConversationState):
        allowed = self.ALLOWED_TRANSITIONS[self.state]

        if new_state not in allowed:
            print(
                f"[REJECTED] {self.state.value} -> {new_state.value}"
            )
            return False

        print(f"[STATE] {self.state.value} -> {new_state.value}")
        self.state = new_state
        return True


class IntentSlotManager:
    def __init__(self):
        self.intent = None
        self.slots = {}

    def set_intent(self, intent: str):
        self.intent = intent

    def set_slot(self, name: str, value: str):
        self.slots[name] = value

    def get_missing_slots(self, required_slots: list[str]):
        return find_missing_slots(self.slots, required_slots)
