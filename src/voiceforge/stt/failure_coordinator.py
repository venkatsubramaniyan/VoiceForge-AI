
class STTFailureCoordinator:
    def __init__(self):
        self.failed_providers = set()

    def handle_failure(self, provider):
        self.failed_providers.add(provider)

        if provider == "azure" and "deepgram" not in self.failed_providers:
            return "fallback_to_deepgram"

        if provider == "deepgram" and "azure" not in self.failed_providers:
            return "fallback_to_azure"

        return "offer_text_input"
