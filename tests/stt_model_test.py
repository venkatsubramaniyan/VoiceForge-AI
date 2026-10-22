from voiceforge.stt.models import TranscriptionResult

result = TranscriptionResult(
    text="Track my order 84312",
    is_final=True,
    provider="azure"
)

print(result)
print("Text:", result.text)
print("Final:", result.is_final)
print("Provider:", result.provider)