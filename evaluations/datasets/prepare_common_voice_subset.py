import csv
import io
import json
import os
import random
import tarfile
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATASET_ID = os.getenv("DATACOLLECTIVE_DATASET_ID")
ARCHIVE_DIR = PROJECT_ROOT / "data" / "common_voice"
OUTPUT_DIR = ARCHIVE_DIR / "evaluation_subset"
SAMPLE_COUNT = 30
RANDOM_SEED = 42


def main():
    if not DATASET_ID:
        raise ValueError("DATACOLLECTIVE_DATASET_ID is missing")

    archives = list(ARCHIVE_DIR.glob("*.tar.gz"))

    if len(archives) != 1:
        raise RuntimeError(
            f"Expected one dataset archive, found {len(archives)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archives[0], "r:gz") as archive:
        metadata_file = archive.extractfile("test.tsv")

        if metadata_file is None:
            raise FileNotFoundError("test.tsv missing from archive")

        with io.TextIOWrapper(
            metadata_file, encoding="utf-8"
        ) as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))

        eligible = [
            row
            for row in rows
            if row["path"]
            and row["sentence"]
            and int(row["up_votes"] or 0)
            > int(row["down_votes"] or 0)
        ]

        rng = random.Random(RANDOM_SEED)
        rng.shuffle(eligible)

        selected = []
        speakers = set()

        for row in eligible:
            speaker = row["client_id"]

            if not speaker or speaker in speakers:
                continue

            selected.append(row)
            speakers.add(speaker)

            if len(selected) == SAMPLE_COUNT:
                break

        if len(selected) < SAMPLE_COUNT:
            raise RuntimeError("Insufficient unique speakers")

        manifest = []

        for index, row in enumerate(selected, start=1):
            filename = Path(row["path"]).name
            member = archive.extractfile(f"clips/{filename}")

            if member is None:
                raise FileNotFoundError(filename)

            destination = OUTPUT_DIR / filename

            with destination.open("wb") as output:
                while chunk := member.read(1024 * 1024):
                    output.write(chunk)

            manifest.append(
                {
                    "sample_id": f"cv_{index:03d}",
                    "audio_path": str(
                        destination.relative_to(PROJECT_ROOT)
                    ).replace("\\", "/"),
                    "reference": row["sentence"],
                    "client_id": row["client_id"],
                    "accent": row["accents"],
                    "source_split": "test",
                    "dataset_id": DATASET_ID,
                }
            )

        manifest_path = OUTPUT_DIR / "manifest.json"

        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print(f"Selected recordings: {len(manifest)}")
    print(f"Unique speakers: {len(speakers)}")
    print(f"Manifest: {manifest_path}")
    print(f"Audio directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()