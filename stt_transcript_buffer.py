
class TranscriptBuffer:
    def __init__(self):
        self.partial_text = ""
        self.final_segments = []
        self.failed = False

    def add(self, result):
        if self.failed:
            return

        if result.is_final:
            self.final_segments.append(result.text)
            self.partial_text = ""
        else:
            self.partial_text = result.text

    def mark_failed(self):
        self.failed = True
        self.partial_text = ""

    def confirmed_text(self):
        return " ".join(self.final_segments)

    def can_process_request(self):
        return not self.failed
