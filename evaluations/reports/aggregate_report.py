
import argparse
import json
from collections import defaultdict
from pathlib import Path

from jiwer import cer, wer

from evaluations.metrics.stt_metrics_engine import normalize_transcript


def generate_report(report_path: str) -> None:
    path = Path(report_path)

    if not path.is_file():
        raise FileNotFoundError(f"Report not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    grouped_results = defaultdict(list)

    for result in report["results"]:
        grouped_results[result["provider"]].append(result)

    print("\n=== STT Provider Comparison ===")

    for provider, results in grouped_results.items():
        successful = [
            result
            for result in results
            if result["status"] == "success"
        ]

        failed_count = len(results) - len(successful)

        print(f"\nProvider: {provider}")
        print(f"Successful: {len(successful)}/{len(results)}")
        print(f"Failed: {failed_count}")

        if not successful:
            print("No successful evaluations.")
            continue

        references = [
            normalize_transcript(result["reference"])
            for result in successful
        ]

        hypotheses = [
            normalize_transcript(result["transcript"])
            for result in successful
        ]

        corpus_wer = wer(references, hypotheses)
        corpus_cer = cer(references, hypotheses)

        true_positives = sum(
            result["metrics"]["true_positives"]
            for result in successful
        )

        false_positives = sum(
            result["metrics"]["false_positives"]
            for result in successful
        )

        false_negatives = sum(
            result["metrics"]["false_negatives"]
            for result in successful
        )

        precision = (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives
            else 0.0
        )

        recall = (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        print(f"Corpus WER: {corpus_wer:.2%}")
        print(f"Corpus CER: {corpus_cer:.2%}")
        print(f"Entity precision: {precision:.2%}")
        print(f"Entity recall: {recall:.2%}")
        print(f"Entity F1: {f1:.2%}")
        print(
            f"Entity counts: TP={true_positives}, "
            f"FP={false_positives}, FN={false_negatives}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate aggregate STT evaluation metrics."
    )

    parser.add_argument(
        "--report",
        required=True,
        help="Path to the saved evaluation JSON report.",
    )

    args = parser.parse_args()
    generate_report(args.report)


if __name__ == "__main__":
    main()
