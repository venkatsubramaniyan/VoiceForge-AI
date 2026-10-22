import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "common_voice"
    / "evaluation_subset"
    / "manifest.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluations"
    / "datasets"
    / "common_voice_evaluation_dataset.json"
)


def main():
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    dataset = []

    for sample in manifest:
        mp3_path = PROJECT_ROOT / sample["audio_path"]
        wav_path = mp3_path.with_suffix(".wav")

        if not wav_path.is_file():
            raise FileNotFoundError(
                f"Converted WAV file missing: {wav_path}"
            )

        dataset.append(
            {
                "id": sample["sample_id"],
                "audio_path": wav_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "reference": sample["reference"],
                "expected_entities": {
                    "order_id": []
                },
                "accent": sample["accent"],
                "noise": "unknown",
                "speaking_style": "unknown",
            }
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            dataset,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Dataset created: {OUTPUT_PATH}")
    print(f"Total samples: {len(dataset)}")
    print("Original evaluation dataset: unchanged")


if __name__ == "__main__":
    main()