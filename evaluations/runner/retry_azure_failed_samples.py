import json
from datetime import datetime, timezone
from pathlib import Path

from evaluations.datasets.dataset_loader import load_dataset
from evaluations.metrics.stt_metrics_engine import evaluate_transcript
from evaluations.providers.azure_stt_adapter import AzureSTTAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluations"
    / "datasets"
    / "common_voice_azure_retry.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluations"
    / "reports"
    / "common_voice_azure_retry_results.json"
)


def main():
    samples = load_dataset(str(DATASET_PATH))
    adapter = AzureSTTAdapter()

    results = []

    print(f"Retrying {len(samples)} samples with Azure only.")

    for sample in samples:
        sample_id = sample["id"]
        print(f"\nSample: {sample_id}")

        try:
            audio_path = PROJECT_ROOT / sample["audio_path"]

            transcript = adapter.transcribe(audio_path)

            metrics = evaluate_transcript(
                reference=sample["reference"],
                hypothesis=transcript,
                expected_entities=sample["expected_entities"],
            )

            results.append(
                {
                    "sample_id": sample_id,
                    "provider": "Azure",
                    "status": "success",
                    "transcript": transcript,
                    "metrics": metrics,
                }
            )

            print(f"Transcript: {transcript}")
            print(f"WER: {metrics['wer']:.2%}")
            print(f"CER: {metrics['cer']:.2%}")

        except Exception as error:
            results.append(
                {
                    "sample_id": sample_id,
                    "provider": "Azure",
                    "status": "failed",
                    "error": str(error),
                }
            )

            print(f"Failed: {error}")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "sample_count": len(samples),
        "providers": ["Azure"],
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    successful = sum(
        result["status"] == "success"
        for result in results
    )

    print("\nAzure retry finished.")
    print(f"Successful: {successful}/{len(samples)}")
    print(f"Failed: {len(samples) - successful}")
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()