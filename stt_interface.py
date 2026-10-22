
from abc import ABC, abstractmethod


class STTInterface(ABC):

    @abstractmethod
    def start(self):
        """Start speech recognition."""
        pass

    @abstractmethod
    def stop(self):
        """Stop speech recognition."""
        pass
