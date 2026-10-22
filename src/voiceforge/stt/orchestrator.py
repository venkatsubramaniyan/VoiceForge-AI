
from voiceforge.stt.azure_adapter import AzureSTTAdapter
from voiceforge.stt.deepgram_adapter import DeepgramSTTAdapter


class STTOrchestrator:
    def __init__(self, controller, adapter_classes=None):
        self.controller = controller
        self.adapter_classes = (
            adapter_classes
            if adapter_classes is not None
            else {
                "azure": AzureSTTAdapter,
                "deepgram": DeepgramSTTAdapter
            }
        )
        self.current_adapter = None
        self.closed = False

    def create_adapter(self, provider, session_id):
        def on_transcription(result):
            self.controller.receive_transcription(
                result,
                session_id
            )

        def on_error(error_message):
            self.controller.report_error(
                provider,
                error_message,
                session_id
            )

        adapter_class = self.adapter_classes[provider]

        return adapter_class(
            on_transcription=on_transcription,
            on_error=on_error
        )

    def start_initial_provider(self):
        if self.closed:
            print("Cannot start STT: orchestrator is closed.")
            return False

        provider = self.controller.active_provider
        session_id = self.controller.active_session_id

        adapter = self.create_adapter(
            provider,
            session_id
        )

        try:
            started = adapter.start()

            if started is False:
                raise RuntimeError(
                    f"{provider} could not start"
                )

            self.current_adapter = adapter
            return True

        except Exception as error:
            print("Initial STT startup failed:", error)

            self.controller.transcript_buffer.mark_failed()
            self.controller.active_provider = None
            self.controller.active_session_id = None

            try:
                adapter.stop()
            except Exception as cleanup_error:
                print(
                    "Initial adapter cleanup failed:",
                    cleanup_error
                )

            return False

    def process_failure(self):
        # A completed customer turn must never start
        # a replacement provider.
        if self.closed:
            return None

        decision = self.controller.process_next_error()

        if decision is None:
            return None

        if self.current_adapter is not None:
            try:
                self.current_adapter.stop()

            except Exception as error:
                print(
                    "Failed to stop previous STT adapter:",
                    error
                )

                if self.controller.pending_provider is not None:
                    self.controller.reject_provider_startup()

                return "offer_text_input"

            self.current_adapter = None

        if decision.startswith("fallback_to_"):
            provider = self.controller.pending_provider
            session_id = self.controller.pending_session_id

            adapter = None

            try:
                adapter = self.create_adapter(
                    provider,
                    session_id
                )

                started = adapter.start()

                if started is False:
                    raise RuntimeError(
                        f"{provider} could not start"
                    )

                self.current_adapter = adapter

                self.controller.confirm_provider_started(
                    provider
                )

                print(
                    "Automatic fallback successful:",
                    provider
                )

            except Exception as error:
                print("Automatic fallback failed:", error)

                if adapter is not None:
                    try:
                        adapter.stop()
                    except Exception as cleanup_error:
                        print(
                            "Fallback adapter cleanup failed:",
                            cleanup_error
                        )

                self.current_adapter = None
                self.controller.reject_provider_startup()

                return "offer_text_input"

        return decision

    def stop(self):
        # Set closed BEFORE stopping the adapter.
        # Its shutdown callbacks may report failures.
        self.closed = True

        if self.current_adapter is not None:
            try:
                self.current_adapter.stop()
            finally:
                self.current_adapter = None
