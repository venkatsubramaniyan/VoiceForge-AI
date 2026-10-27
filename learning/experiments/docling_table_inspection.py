
import json
from pathlib import Path

json_path = Path(
    "learning/data/insurance-policies/"
    "star-first-comprehensive-policy.json"
)

with json_path.open("r", encoding="utf-8") as file:
    document = json.load(file)

tables = document.get("tables", [])

print("[TABLE COUNT]", len(tables))

if tables:
    first_table = tables[0]
    table_data = first_table.get("data", {})

    print("[ROWS]", table_data.get("num_rows"))
    print("[COLUMNS]", table_data.get("num_cols"))

    print("\n[FIRST 10 TABLE CELLS]")

    for cell in table_data.get("table_cells", [])[:10]:
        print(
            "Row:", cell.get("start_row_offset_idx"),
            "Column:", cell.get("start_col_offset_idx"),
            "Text:", cell.get("text"),
        )

print("\n[RECONSTRUCTED FIRST TABLE]")

rows = table_data["num_rows"]
cols = table_data["num_cols"]

grid = [["" for _ in range(cols)] for _ in range(rows)]

for cell in table_data["table_cells"]:
    row = cell["start_row_offset_idx"]
    col = cell["start_col_offset_idx"]

    grid[row][col] = cell.get("text", "")

for row_index, row_values in enumerate(grid):
    print(f"Row {row_index}: {' | '.join(row_values)}")

print("\n[FIRST TABLE PROVENANCE]")

for provenance in first_table.get("prov", []):
    print("Source page:", provenance.get("page_no"))
    print("Bounding box:", provenance.get("bbox"))
