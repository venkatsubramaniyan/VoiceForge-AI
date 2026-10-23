
# Simulated agent playback and microphone VAD events.
# Each event represents one 32 ms frame.

events = [
    (True, False),
    (True, True),     # First overlapping frame
    (True, True),     # Second overlapping frame
    (False, True),    # Agent stops; customer continues
    (False, True),
    (False, False),
]



consecutive_speech_frames = 0
min_speech_frames = 3

for frame_number, (agent_is_speaking, customer_speech_detected) in enumerate(
    events, start=1
):
    if agent_is_speaking and customer_speech_detected:
        consecutive_speech_frames += 1

        if consecutive_speech_frames == min_speech_frames:
            print(
                f"Frame {frame_number}: "
                "Potential double-talk detected"
            )
    else:
        consecutive_speech_frames = 0

print("Simulation complete.")
