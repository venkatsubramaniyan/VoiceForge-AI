from __future__ import annotations

from collections.abc import Callable

import azure.cognitiveservices.speech as speechsdk


class AzurePushRecognizer:
    """Incremental Azure Speech recognizer fed with validated browser PCM."""

    def __init__(
        self,
        *,
        on_partial: Callable[[str], None],
        on_final: Callable[[str], None],
        on_error: Callable[[], None],
        key: str,
        region: str,
        language: str = "en-IN",
    ) -> None:
        if not key or not region:
            raise ValueError("Azure Speech credentials are unavailable")
        self._on_partial = on_partial
        self._on_final = on_final
        self._on_error = on_error
        fmt = speechsdk.audio.AudioStreamFormat(
            samples_per_second=16_000, bits_per_sample=16, channels=1,
        )
        self._stream = speechsdk.audio.PushAudioInputStream(stream_format=fmt)
        audio = speechsdk.audio.AudioConfig(stream=self._stream)
        config = speechsdk.SpeechConfig(subscription=key, region=region)
        config.speech_recognition_language = language
        self._recognizer = speechsdk.SpeechRecognizer(
            speech_config=config, audio_config=audio,
        )
        self._recognizer.recognizing.connect(self._recognizing)
        self._recognizer.recognized.connect(self._recognized)
        self._recognizer.canceled.connect(self._canceled)
        self._closed = False

    def _recognizing(self, event) -> None:
        text = event.result.text.strip()
        if text:
            self._on_partial(text)

    def _recognized(self, event) -> None:
        result = event.result
        if result.reason == speechsdk.ResultReason.RecognizedSpeech and result.text.strip():
            self._on_final(result.text.strip())

    def _canceled(self, _event) -> None:
        self._on_error()

    def start(self) -> None:
        self._recognizer.start_continuous_recognition_async().get()

    def write(self, pcm: bytes) -> None:
        if self._closed:
            raise RuntimeError("Speech recognizer is closed")
        self._stream.write(pcm)

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.close()
        finally:
            self._recognizer.stop_continuous_recognition_async().get()
