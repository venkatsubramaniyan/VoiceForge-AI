import os
from pathlib import Path

from dotenv import load_dotenv
from datacollective import download_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


def main():
    dataset_id = os.getenv("DATACOLLECTIVE_DATASET_ID")
    api_key = os.getenv("MDC_API_KEY")

    if not dataset_id:
        raise ValueError("DATACOLLECTIVE_DATASET_ID is missing from .env")

    if not api_key:
        raise ValueError("MDC_API_KEY is missing from .env")

    download_directory = PROJECT_ROOT / "data" / "common_voice"
    download_directory.mkdir(parents=True, exist_ok=True)

    print(f"Dataset ID: {dataset_id}")
    print(f"Download directory: {download_directory}")
    print("Starting Mozilla Common Voice download...")

    archive_path = download_dataset(
        dataset_id=dataset_id,
        download_directory=str(download_directory),
        show_progress=True,
        overwrite_existing=False,
        extract=False,
    )

    print(f"Download complete: {archive_path}")


if __name__ == "__main__":
    main()