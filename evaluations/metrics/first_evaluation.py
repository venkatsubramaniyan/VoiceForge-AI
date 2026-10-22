from jiwer import wer, cer

reference = "order 4874"
hypothesis = "order 4875"

word_error_rate = wer(reference, hypothesis)
character_error_rate = cer(reference, hypothesis)

print(f"Reference: {reference}")
print(f"Hypothesis: {hypothesis}")
print(f"WER: {word_error_rate:.2%}")
print(f"CER: {character_error_rate:.2%}")
