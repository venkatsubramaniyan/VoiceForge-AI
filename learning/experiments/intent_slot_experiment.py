from voiceforge.conversation import IntentSlotManager


def main():
    manager = IntentSlotManager()

    # Customer wants to renew a policy
    manager.set_intent("renew_policy")

    required_slots = ["policy_number"]

    print(f"[INTENT] {manager.intent}")
    print(f"[MISSING] {manager.get_missing_slots(required_slots)}")

    # Customer provides the missing information
    manager.set_slot("policy_number", "12345")

    print(f"[SLOTS] {manager.slots}")
    print(f"[MISSING] {manager.get_missing_slots(required_slots)}")


if __name__ == "__main__":
    main()