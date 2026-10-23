
from voiceforge.endpointing import EndpointingController, State

controller = EndpointingController(
    silence_threshold=0.5,
    min_speech_frames=3,
)

# Simulated audio events
events = [
    (False, 0.000),
    (True, 0.032),
    (True, 0.064),
    (True, 0.096),
    (False, 0.128),
    (False, 0.728),  # 600 ms silence
    (True, 0.760),   # New speech begins
    (True, 0.792),
    (True, 0.824),
    (False, 0.856),
    (False, 1.456),
]


for is_speech, timestamp in events:
    controller.process(is_speech, timestamp)
    if controller.state == State.TURN_COMPLETE:
        controller.reset()
