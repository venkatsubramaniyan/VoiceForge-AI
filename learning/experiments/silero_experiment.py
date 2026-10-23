
import sys
import wave

import numpy as np
import torch
from silero_vad import load_silero_vad

from voiceforge.endpointing import EndpointingController, State


def main():
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "speech_test.wav"

    model = load_silero_vad()
    model.reset_states()

    controller = EndpointingController(silence_threshold=0.5)

    completed_turns = 0

    with wave.open(audio_path, "rb") as wav:
        if (
            wav.getframerate() != 16000
            or wav.getnchannels() != 1
            or wav.getsampwidth() != 2
        ):
            raise ValueError("Expected 16 kHz mono 16-bit PCM WAV")

        audio_bytes = wav.readframes(wav.getnframes())

    audio = np.frombuffer(audio_bytes, dtype=np.int16)
    audio = audio.astype(np.float32) / 32768.0

    chunk_size = 512
    speech_threshold = 0.5
    sample_rate = 16000

    for start in range(0, len(audio) - chunk_size + 1, chunk_size):
        chunk = audio[start : start + chunk_size]
        tensor = torch.from_numpy(chunk)

        probability = model(tensor, sample_rate).item()
        is_speech = probability >= speech_threshold

        timestamp = start / sample_rate

        controller.process(is_speech, timestamp)

        if controller.state == State.TURN_COMPLETE:
            completed_turns += 1
            controller.reset()

    print("\n--- Recording Summary ---")
    print(f"Audio file finished: {audio_path}")
    print(f"Completed turns: {completed_turns}")
    print(f"Final endpointing state: {controller.state.value}")

    if controller.state == State.POSSIBLE_END:
        print("Result: Recording ended with an unfinished turn.")

    elif controller.state == State.SPEAKING:
        print("Result: Recording ended while speech was active.")
    else:
        print("Result: No unfinished turn remains.")


if __name__ == "__main__":
    main()
