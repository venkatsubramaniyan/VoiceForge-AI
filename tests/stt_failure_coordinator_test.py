
from voiceforge.stt.failure_coordinator import STTFailureCoordinator

coordinator = STTFailureCoordinator()

first_decision = coordinator.handle_failure("azure")
print("Azure failed:", first_decision)

second_decision = coordinator.handle_failure("deepgram")
print("Deepgram failed:", second_decision)

assert first_decision == "fallback_to_deepgram"
assert second_decision == "offer_text_input"

print("STT FAILURE COORDINATOR TEST PASSED")
