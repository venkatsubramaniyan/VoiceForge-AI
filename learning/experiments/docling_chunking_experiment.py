
import json
from pathlib import Path

from docling.chunking import HierarchicalChunker
from docling_core.types.doc import DoclingDocument


# Load the structured document saved earlier
json_path = Path(
    "learning/data/insurance-policies/"
    "star-first-comprehensive-policy.json"
)

with json_path.open("r", encoding="utf-8") as file:
    document_data = json.load(file)

document = DoclingDocument.model_validate(document_data)

# Generate structure-aware chunks
chunker = HierarchicalChunker()
chunks = list(chunker.chunk(dl_doc=document))

print("[TOTAL CHUNKS]", len(chunks))

print("\n[FIRST 3 CHUNKS]")

for index, chunk in enumerate(chunks[:3], start=1):
    print(f"\n--- CHUNK {index} ---")
    print("Headings:", chunk.meta.headings)
    print("Text:", chunk.text[:500])

print("\n[DELIVERY-RELATED CHUNKS]")

for index, chunk in enumerate(chunks, start=1):
    headings = chunk.meta.headings or []
    searchable_text = " ".join(headings) + " " + chunk.text

    if any(
        keyword in searchable_text.lower()
        for keyword in ["delivery", "new born", "waiting period"]
    ):
        print(f"\n--- CHUNK {index} ---")
        print("Headings:", headings)
        print("Text:", chunk.text[:1500])

print("\n[DELIVERY SECTION — CHUNKS 28 TO 35]")

for index in range(28, 36):
    chunk = chunks[index - 1]

    print(f"\n--- CHUNK {index} ---")
    print("Headings:", chunk.meta.headings)
    print("Text:", chunk.text[:1200])
