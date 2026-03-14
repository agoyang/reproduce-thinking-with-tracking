from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .parsing import extract_answer_letter


REPORT_TARGETS = {
    ("seed2.0-mini", "plain"): 47.4,
    ("seed2.0-mini", "thinking_with_tracking_bbox"): 51.3,
}

REPORT_NOTE = (
    "The Seed2.0 model card reports 47.4 for Seed2.0 Mini on TOMATO and 51.3 for "
    "Seed2.0 Mini with Thinking with Tracking."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", default=["./results/tomato"])
    parser.add_argument("--compare-report", action="store_true")
    return parser.parse_args()


def iter_result_files(paths: list[str]) -> list[Path]:
    result_files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if path.is_file():
            result_files.append(path)
        elif path.is_dir():
            result_files.extend(
                sorted(
                    candidate
                    for candidate in path.rglob("*.jsonl")
                    if not candidate.name.endswith(".failures.jsonl")
                )
            )
        else:
            raise FileNotFoundError(f"Result path does not exist: {path}")
    return result_files


def _fmt_ratio(correct: int, total: int) -> str:
    accuracy = 0.0 if total == 0 else 100.0 * correct / total
    return f"{correct}/{total} = {accuracy:.2f}%"


def score_file(result_file: Path, compare_report: bool) -> None:
    overall_correct = 0
    overall_total = 0
    by_reason = defaultdict(lambda: [0, 0])
    by_demo = defaultdict(lambda: [0, 0])
    model_label = ""
    mode = ""
    skipped_records = 0

    with result_file.open("r") as handle:
        for line in handle:
            record = json.loads(line)
            if "response" not in record or "index2ans" not in record:
                skipped_records += 1
                continue

            gt_letter = record.get("gt_letter")
            if not gt_letter:
                gt = record.get("gt")
                if isinstance(gt, list) and gt:
                    gt_letter = gt[0]
                else:
                    skipped_records += 1
                    continue

            model_label = record.get("model_label", model_label)
            mode = record.get("mode", mode)
            parsed_response = record.get("parsed_response") or extract_answer_letter(
                record["response"], record["index2ans"]
            )
            is_correct = parsed_response == gt_letter

            overall_total += 1
            overall_correct += int(is_correct)

            reason_bucket = by_reason[record["reasoning_type"]]
            reason_bucket[0] += int(is_correct)
            reason_bucket[1] += 1

            demo_bucket = by_demo[record["demonstration_type"]]
            demo_bucket[0] += int(is_correct)
            demo_bucket[1] += 1

    print(result_file)
    if overall_total == 0:
        print("skipped: no scorable result records")
        if skipped_records:
            print(f"ignored records: {skipped_records}")
        print()
        return

    print(f"overall: {_fmt_ratio(overall_correct, overall_total)}")

    print("by reasoning type:")
    for reasoning_type in sorted(by_reason):
        correct, total = by_reason[reasoning_type]
        print(f"  {reasoning_type}: {_fmt_ratio(correct, total)}")

    print("by demonstration type:")
    for demo_type in sorted(by_demo):
        correct, total = by_demo[demo_type]
        print(f"  {demo_type}: {_fmt_ratio(correct, total)}")

    if compare_report:
        target = REPORT_TARGETS.get((model_label, mode))
        if target is not None:
            actual = 0.0 if overall_total == 0 else 100.0 * overall_correct / overall_total
            delta = actual - target
            print(f"report target: {target:.1f}%")
            print(f"delta vs report: {delta:+.2f} points")
            print(f"note: {REPORT_NOTE}")

    if skipped_records:
        print(f"ignored records: {skipped_records}")

    print()


def main() -> None:
    args = parse_args()
    result_files = iter_result_files(args.paths)
    if not result_files:
        raise FileNotFoundError("No result files were found.")

    for result_file in result_files:
        score_file(result_file=result_file, compare_report=args.compare_report)


if __name__ == "__main__":
    main()
