import json
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)


# Location of our insurance policy PDF
pdf_path = Path(
    "learning/data/insurance-policies/"
    "star-first-comprehensive-policy.pdf"
)

if not pdf_path.is_file():
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

print("[INPUT FILE]", pdf_path.name)


# Configure Docling without OCR
pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = False

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)


# Extract the document
start_time = time.perf_counter()

result = converter.convert(pdf_path)

elapsed_time = time.perf_counter() - start_time

document = result.document
markdown_text = document.export_to_markdown()


# Display extraction results
print("[PAGE COUNT]", len(document.pages))
print("[EXTRACTED CHARACTERS]", len(markdown_text))
print("[PROCESSING TIME]", round(elapsed_time, 2), "seconds")

print("\n[FIRST 1000 CHARACTERS]")
print(markdown_text[:1000])
print("\n[DOCUMENT STRUCTURE]")

print("Tables detected:", len(document.tables))
print("Pictures detected:", len(document.pictures))

print("\n[FIRST 10 STRUCTURAL ELEMENTS]")

for index, (element, level) in enumerate(document.iterate_items()):
    if index >= 10:
        break

    print(
        f"{index + 1}. "
        f"Type: {element.label} | "
        f"Text: {getattr(element, 'text', '')[:100]}"
    )
output_path = Path(
    "learning/data/insurance-policies/"
    "star-first-comprehensive-policy.json"
)

with output_path.open("w", encoding="utf-8") as file:
    json.dump(
        document.export_to_dict(),
        file,
        ensure_ascii=False,
        indent=2,
    )

print("\n[STRUCTURED JSON SAVED]", output_path)
