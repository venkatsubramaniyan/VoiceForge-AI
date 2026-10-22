
import jiwer


normalizer = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
])

reference = "Track my order AB-1234!"
hypothesis = "track my order AB-1235."

normalized_reference = normalizer(reference)
normalized_hypothesis = normalizer(hypothesis)

print("Original reference:", reference)
print("Original hypothesis:", hypothesis)
print("Normalized reference:", normalized_reference)
print("Normalized hypothesis:", normalized_hypothesis)

print(f"WER: {jiwer.wer(normalized_reference, normalized_hypothesis):.2%}")
print(f"CER: {jiwer.cer(normalized_reference, normalized_hypothesis):.2%}")
