import re
import string


def normalize_transcript(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


reference = "order 4874"
azure_output = "Order 4874."

normalized_reference = normalize_transcript(reference)
normalized_azure = normalize_transcript(azure_output)

print("Normalized reference:", normalized_reference)
print("Normalized Azure:", normalized_azure)
print("Match:", normalized_reference == normalized_azure)
