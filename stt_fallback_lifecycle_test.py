
class ProviderLifecycle:
    def __init__(self, provider):
        self.active_provider = provider
        self.pending_provider = None

    def prepare_fallback(self, provider):
        self.active_provider = None
        self.pending_provider = provider

    def confirm_started(self, provider):
        if provider != self.pending_provider:
            raise ValueError("Unexpected provider startup")

        self.active_provider = provider
        self.pending_provider = None

    def reject_startup(self):
        self.pending_provider = None


def main():
    lifecycle = ProviderLifecycle("azure")

    lifecycle.prepare_fallback("deepgram")

    assert lifecycle.active_provider is None
    assert lifecycle.pending_provider == "deepgram"

    print("Fallback prepared, but Deepgram is not active.")

    lifecycle.confirm_started("deepgram")

    assert lifecycle.active_provider == "deepgram"
    assert lifecycle.pending_provider is None

    print("Deepgram successfully activated.")

    lifecycle.prepare_fallback("azure")
    lifecycle.reject_startup()

    assert lifecycle.active_provider is None
    assert lifecycle.pending_provider is None

    print("Failed replacement startup did not activate Azure.")

    print("STT FALLBACK LIFECYCLE TEST PASSED")


if __name__ == "__main__":
    main()
