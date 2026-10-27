
import json
from pathlib import Path

from docling.chunking import HybridChunker
from docling_core.types.doc import DoclingDocument
import tiktoken
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer


json_path = Path(
    "learning/data/insurance-policies/"
    "star-first-comprehensive-policy.json"
)

with json_path.open("r", encoding="utf-8") as file:
    document_data = json.load(file)

document = DoclingDocument.model_validate(document_data)

# Apply token-aware chunking
tokenizer = OpenAITokenizer(
    tokenizer=tiktoken.encoding_for_model("text-embedding-3-large"),
    max_tokens=1024,
)

chunker = HybridChunker(
    tokenizer=tokenizer,
    merge_peers=True,
)
chunks = list(chunker.chunk(dl_doc=document))

print("[TOTAL HYBRID CHUNKS]", len(chunks))

print("\n[DELIVERY-RELATED HYBRID CHUNKS]")

for index, chunk in enumerate(chunks, start=1):
    enriched_text = chunker.contextualize(chunk)

    if any(
        keyword in enriched_text.lower()
        for keyword in [
            "caesarean",
            "waiting period of 24 months",
            "both self and spouse",
        ]
    ):
        print(f"\n--- CHUNK {index} ---")
        print("Headings:", chunk.meta.headings)
        print("Text:", enriched_text[:1200])
print("\n[COMPLETE DELIVERY CHUNKS]")

for chunk_number in [14, 15]:
    chunk = chunks[chunk_number - 1]
    text = chunker.contextualize(chunk)

    print(f"\n--- CHUNK {chunk_number} ---")
    print("Token count:", len(tokenizer.tokenizer.encode(text)))
    print("Complete text:")
    print(text)

print("\n[CHUNK SOURCE METADATA]")

for chunk_number in [14, 15]:
    chunk = chunks[chunk_number - 1]

    print(f"\n--- CHUNK {chunk_number} ---")
    print("Headings:", chunk.meta.headings)

    page_numbers = set()

    for item in chunk.meta.doc_items:
        for provenance in item.prov:
            page_numbers.add(provenance.page_no)

    print("Source pages:", sorted(page_numbers))
    print("Document items:", len(chunk.meta.doc_items))

print("\n[STRUCTURAL REFERENCES]")

for chunk_number in [13, 14, 15]:
    chunk = chunks[chunk_number - 1]

    print(f"\n--- CHUNK {chunk_number} ---")

    for item in chunk.meta.doc_items:
        print(
            "Reference:", item.self_ref,
            "| Type:", item.label,
            "| Parent:", item.parent.cref if item.parent else None,
        )
print("\n[SECTION HEADING HISTORY]")

targets = {
    "#/tables/0",
    "#/texts/87",
}

recent_headings = []

for item, level in document.iterate_items():

    if item.label == "section_header":
        recent_headings.append(
            (item.self_ref, getattr(item, "text", ""))
        )

    if item.self_ref in targets:
        print(f"\nTarget: {item.self_ref}")
        print("Recent section headings:")

        for ref, heading in recent_headings[-6:]:
            print(f"  {ref}: {heading}")

print("\n[HEADING LEVELS]")

target_refs = {
    "#/texts/74",
    "#/texts/77",
    "#/texts/80",
    "#/texts/81",
    "#/texts/84",
    "#/texts/86",
}

for item, level in document.iterate_items():
    if item.self_ref in target_refs:
        print(
            "Reference:", item.self_ref,
            "| Text:", getattr(item, "text", ""),
            "| Label:", item.label,
            "| Level:", level,
        )
print("\n[ALL DOCUMENT HEADINGS]")

for item, level in document.iterate_items():
    if item.label == "section_header":
        pages = sorted({
            prov.page_no
            for prov in item.prov
        })

        print(
            f"Page {pages}: "
            f"{getattr(item, 'text', '')}"
        )
