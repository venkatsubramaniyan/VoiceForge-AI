
import json
from pathlib import Path

import tiktoken
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.types.doc import DoclingDocument


json_path = Path(
    "learning/data/insurance-policies/"
    "star-first-comprehensive-policy.json"
)

with json_path.open("r", encoding="utf-8") as file:
    document = DoclingDocument.model_validate(json.load(file))

tokenizer = OpenAITokenizer(
    tokenizer=tiktoken.encoding_for_model("text-embedding-3-large"),
    max_tokens=1024,
)

chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
chunks = list(chunker.chunk(dl_doc=document))


# Identify the delivery section boundaries in reading order.
# These boundaries are verified for this brochure only.
section_name = "Delivery and New Born Cover"
next_section_name = "Bariatric Surgery"

section_refs = set()
inside_section = False

for item, level in document.iterate_items():
    heading = getattr(item, "text", "")

    if item.label == "section_header":
        if heading == section_name:
            inside_section = True
        elif heading == next_section_name:
            inside_section = False

    if inside_section:
        section_refs.add(item.self_ref)


print("[DELIVERY SECTION CHUNKS]")

for index, chunk in enumerate(chunks, start=1):
    chunk_refs = {
        item.self_ref for item in chunk.meta.doc_items
    }

    if chunk_refs & section_refs:
        print(
            f"Chunk {index} | "
            f"Main section: {section_name} | "
            f"Local heading: {chunk.meta.headings}"
        )

print("\n[SECTION BOUNDARY VALIDATION]")

bariatric_refs = set()
inside_bariatric = False

for item, level in document.iterate_items():
    if (
        item.label == "section_header"
        and getattr(item, "text", "") == "Bariatric Surgery"
    ):
        inside_bariatric = True

    if inside_bariatric:
        bariatric_refs.add(item.self_ref)

for index, chunk in enumerate(chunks, start=1):
    refs = {item.self_ref for item in chunk.meta.doc_items}

    if refs & bariatric_refs and refs & section_refs:
        print("OVERLAPPING SECTION:", index)

print("\n[ENRICHED CHUNK METADATA]")

for index, chunk in enumerate(chunks, start=1):
    chunk_refs = {
        item.self_ref for item in chunk.meta.doc_items
    }

    if not chunk_refs & section_refs:
        continue

    pages = sorted({
        provenance.page_no
        for item in chunk.meta.doc_items
        for provenance in item.prov
    })

    record = {
        "chunk_id": f"star-comprehensive-{index}",
        "document_name": "star-first-comprehensive-policy.pdf",
        "section": section_name,
        "local_headings": chunk.meta.headings or [],
        "page_numbers": pages,
        "content": chunker.contextualize(chunk),
    }

    print({
        key: value
        for key, value in record.items()
        if key != "content"
    })
    print("Content characters:", len(record["content"]))



print("\n[SECTION-AWARE EVIDENCE EXPANSION]")

# Build records for our validated delivery section.
records = []

for index, chunk in enumerate(chunks, start=1):
    chunk_refs = {
        item.self_ref for item in chunk.meta.doc_items
    }

    if not chunk_refs & section_refs:
        continue

    records.append({
        "chunk_id": f"star-comprehensive-{index}",
        "document_name": "star-first-comprehensive-policy.pdf",
        "section": section_name,
        "content": chunker.contextualize(chunk),
    })

# Simulate a search result that returns the benefits table.
retrieved_chunk = next(
    record for record in records
    if "7,50,000/-" in record["content"]
    and "Caesarean" in record["content"]
)

# Find related evidence within the same document and section.
def expand_section_evidence(records, retrieved_chunk):
    """Find related chunks in the same document and section."""
    return [
        record
        for record in records
        if record["document_name"] == retrieved_chunk["document_name"]
        and record["section"] == retrieved_chunk["section"]
    ]


related_chunks = expand_section_evidence(
    records,
    retrieved_chunk,
)

print("Retrieved chunk:", retrieved_chunk["chunk_id"])
print("Related evidence:")

for record in related_chunks:
    print(" -", record["chunk_id"])

