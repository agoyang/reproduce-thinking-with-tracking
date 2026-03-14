from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


TOTAL_TOMATO_QUERIES = 1484


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tomato-root", type=str, default=".")
    parser.add_argument("--mode", type=str, required=True)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--total-queries", type=int, default=TOTAL_TOMATO_QUERIES)
    parser.add_argument("--total-frames", type=int, default=16)
    parser.add_argument("--model-label", type=str, default="seed2.0-mini")
    return parser.parse_args()


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r") as handle:
        return sum(1 for _ in handle)


def main() -> None:
    args = parse_args()
    tomato_root = Path(args.tomato_root).resolve()
    result_path = (
        tomato_root
        / "results"
        / "tomato"
        / args.mode
        / str(args.total_frames)
        / f"{args.model_label}.jsonl"
    )
    python_bin = tomato_root / ".venv" / "bin" / "python"
    cmd = [
        str(python_bin),
        "-m",
        "seed2_tomato.evaluate",
        "--tomato-root",
        str(tomato_root),
        "--mode",
        args.mode,
        "--model-label",
        args.model_label,
        "--total-frames",
        str(args.total_frames),
        "--workers",
        "1",
    ]

    restart_count = 0
    while True:
        completed = count_lines(result_path)
        if completed >= args.total_queries:
            print(f"{args.mode} complete: {completed}/{args.total_queries}")
            return

        print(f"Launching {args.mode} from {completed}/{args.total_queries}")
        started = time.time()
        exit_code = subprocess.call(cmd, cwd=tomato_root)
        elapsed = time.time() - started
        completed_after = count_lines(result_path)

        if completed_after >= args.total_queries:
            print(f"{args.mode} complete: {completed_after}/{args.total_queries}")
            return

        restart_count += 1
        print(
            f"{args.mode} stopped: "
            f"exit_code={exit_code}, elapsed={elapsed:.1f}s, "
            f"progress={completed_after - completed:+d}, "
            f"completed={completed_after}/{args.total_queries}, "
            f"restart_count={restart_count}"
        )
        sys.stdout.flush()
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
