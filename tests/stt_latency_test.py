
import os
import time
import threading

from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk


def main():
    load_dotenv()

    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise RuntimeError(
            "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION "
            "must be configured in .env"
        )

    speech_config = speechsdk.SpeechConfig(
        subscription=speech_key,
        region=speech_region,
    )

    speech_config.speech_recognition_language = "en-IN"

    audio_config = speechsdk.audio.AudioConfig(
        use_default_microphone=True
    )

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    session_stopped = threading.Event()
    first_partial_ms = None
    first_final_ms = None
    partial_count = 0
    final_count = 0

    start_time = None

    def elapsed_ms():
        return round(
            (time.perf_counter() - start_time) * 1000,
            1,
        )

    def on_recognizing(event):
        nonlocal first_partial_ms, partial_count

        if not event.result.text.strip():
            return

        elapsed = elapsed_ms()
        partial_count += 1

        if first_partial_ms is None:
            first_partial_ms = elapsed

        print(
            f"[{elapsed:8.1f} ms] "
            f"PARTIAL: {event.result.text}"
        )

    def on_recognized(event):
        nonlocal first_final_ms, final_count

        if (
            event.result.reason
            != speechsdk.ResultReason.RecognizedSpeech
        ):
            return

        if not event.result.text.strip():
            return

        elapsed = elapsed_ms()
        final_count += 1

        if first_final_ms is None:
            first_final_ms = elapsed

        print(
            f"[{elapsed:8.1f} ms] "
            f"FINAL: {event.result.text}"
        )

    def on_canceled(event):
        print("Recognition canceled:", event.reason)

        if event.error_details:
            print("Error details:", event.error_details)

        session_stopped.set()

    def on_session_stopped(event):
        print("Recognition session stopped.")
        session_stopped.set()

    recognizer.recognizing.connect(on_recognizing)
    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(on_session_stopped)

    print("Starting Azure STT latency experiment...")
    print()
    print("Speak this sentence naturally:")
    print(
        '"Hello, I would like to track my order '
        '4874, please."'
    )
    print()

    start_time = time.perf_counter()

    try:
        recognizer.start_continuous_recognition_async().get()

        input(
            "Press Enter AFTER Azure displays "
            "the final transcript...\n"
        )

    finally:
        recognizer.stop_continuous_recognition_async().get()

        # Allow session-stop callbacks to finish.
        session_stopped.wait(timeout=3)

    print()
    print("========== STT LATENCY RESULTS ==========")
    print("Partial events:", partial_count)
    print("Final events:", final_count)
    print("First partial arrival (ms):", first_partial_ms)
    print("First final arrival (ms):", first_final_ms)

    if (
        first_partial_ms is not None
        and first_final_ms is not None
    ):
        print(
            "First partial-to-final gap (ms):",
            round(first_final_ms - first_partial_ms, 1),
        )

    if final_count == 0:
        raise AssertionError(
            "No final transcript was received."
        )

    print("STT LATENCY TEST PASSED")


if __name__ == "__main__":
    main()
