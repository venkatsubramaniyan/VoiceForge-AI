
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluations.datasets.dataset_loader import (
    PROJECT_ROOT,
    load_dataset,
)
from evaluations.metrics.stt_metrics_engine import (
    evaluate_transcript,
)
from evaluations.providers.azure_stt_adapter import (
    AzureSTTAdapter,
)
from evaluations.providers.deepgram_stt_adapter import (
    DeepgramSTTAdapter,
)


def run_evaluation(dataset_path: str, output_path: str) -> None:
    samples = load_dataset(dataset_path)

    providers = {
        "Azure": AzureSTTAdapter(),
        "Deepgram": DeepgramSTTAdapter(),
    }

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_path,
        "sample_count": len(samples),
        "providers": list(providers.keys()),
        "results": [],
    }

    print(f"\nLoaded {len(samples)} evaluation samples.")
    print(f"Providers: {', '.join(providers)}")

    for sample in samples:
        sample_id = sample["id"]
        audio_path = Path(sample["audio_path"])

        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path

        print(f"\n{'=' * 55}")
        print(f"Sample: {sample_id}")
        print(f"Reference: {sample['reference']}")
        print(f"{'=' * 55}")

        for provider_name, adapter in providers.items():
            print(f"\nEvaluating with {provider_name}...")

            result_record = {
                "sample_id": sample_id,
                "provider": provider_name,
                "audio_path": sample["audio_path"],
                "reference": sample["reference"],
                "expected_entities": sample["expected_entities"],
                "accent": sample["accent"],
                "noise": sample["noise"],
                "speaking_style": sample["speaking_style"],
            }

            try:
                transcript = adapter.transcribe(str(audio_path))

                metrics = evaluate_transcript(
                    reference=sample["reference"],
                    hypothesis=transcript,
                    expected_entities=sample["expected_entities"],
                )

                result_record.update({
                    "status": "success",
                    "transcript": transcript,
                    "metrics": metrics,
                })

                print(f"Transcript: {transcript}")
                print(f"WER: {metrics['wer']:.2%}")
                print(f"CER: {metrics['cer']:.2%}")
                print(f"Entity F1: {metrics['entity_f1']:.2%}")
                print(
                    "Exact entity match: "
                    f"{metrics['entity_exact_match']}"
                )

            except Exception as error:
                result_record.update({
                    "status": "failed",
                    "error": str(error),
                })

                print(
                    f"{provider_name} evaluation failed "
                    f"for {sample_id}: {error}"
                )

            report["results"].append(result_record)

    output = Path(output_path)

    if not output.is_absolute():
        output = PROJECT_ROOT / output

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    successful = sum(
        result["status"] == "success"
        for result in report["results"]
    )

    failed = len(report["results"]) - successful

    print("\nEvaluation run finished.")
    print(f"Successful evaluations: {successful}")
    print(f"Failed evaluations: {failed}")
    print(f"Report saved to: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate STT providers using a JSON dataset."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the STT evaluation dataset JSON file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path where the JSON evaluation report will be saved.",
    )

    args = parser.parse_args()

    run_evaluation(args.dataset, args.output)


if __name__ == "__main__":
    main()
