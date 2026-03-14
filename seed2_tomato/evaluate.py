from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from pathlib import Path

from .dataset import DEMONSTRATION_TYPES
from .dataset import REASONING_TYPES
from .dataset import TomatoQuery
from .dataset import load_queries
from .dataset import validate_choices
from .env import load_env_file
from .parsing import extract_answer_letter
from .prompts import build_plain_prompt
from .prompts import build_tracking_bbox_prompt
from .seed_client import create_client
from .seed_client import generate_completion
from .seed_client import resolve_model_id
from .video_utils import sample_video_frames

try:
    from tqdm import tqdm
except ModuleNotFoundError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


SUPPORTED_MODEL_LABELS = ["seed2.0-mini"]
SUPPORTED_MODES = ["plain", "thinking_with_tracking_bbox"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tomato-root", type=str, default=".")
    parser.add_argument("--output-root", type=str, default="./results")
    parser.add_argument("--model-label", type=str, choices=SUPPORTED_MODEL_LABELS, default="seed2.0-mini")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=SUPPORTED_MODES, required=True)
    parser.add_argument("--reasoning-type", type=str, default="ALL")
    parser.add_argument("--demonstration-type", type=str, default="ALL")
    parser.add_argument("--total-frames", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _mode_settings(mode: str) -> tuple:
    if mode == "plain":
        return build_plain_prompt, False, False
    if mode == "thinking_with_tracking_bbox":
        return build_tracking_bbox_prompt, False, True
    raise ValueError(f"Unsupported mode: {mode}")


def _load_existing_ids(output_file: Path) -> set[str]:
    if not output_file.exists():
        return set()

    existing_ids: set[str] = set()
    with output_file.open("r") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("query_uid"):
                existing_ids.add(record["query_uid"])
            elif record.get("reasoning_type") is not None:
                existing_ids.add(f"{record['reasoning_type']}:{record['id']}")
            else:
                existing_ids.add(record["id"])
    return existing_ids


def _ensure_videos_present(tomato_root: Path, queries: list[TomatoQuery]) -> None:
    missing = [query.video_path(tomato_root) for query in queries if not query.video_path(tomato_root).exists()]
    if missing:
        first_missing = missing[0]
        raise FileNotFoundError(
            "TOMATO videos are missing. "
            f"Expected at least: {first_missing}. "
            "Download the official videos and unzip them under TOMATO/videos/."
        )


def _run_single_query(
    query: TomatoQuery,
    tomato_root: Path,
    mode: str,
    model_label: str,
    model_id: str,
    total_frames: int,
    max_tokens: int,
    client=None,
) -> dict:
    prompt_builder, annotate_frames, include_frame_labels = _mode_settings(mode)
    owns_client = client is None
    if client is None:
        client = create_client()

    try:
        frames = sample_video_frames(
            video_path=query.video_path(tomato_root),
            total_frames=total_frames,
            annotate=annotate_frames,
        )
        system_prompt, user_prompt, all_choices, index2ans = prompt_builder(
            question=query.question,
            options=query.options,
            num_frames=total_frames,
        )
        response = generate_completion(
            client=client,
            model_id=model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            base64_frames=frames,
            include_frame_labels=include_frame_labels,
            max_tokens=max_tokens,
        )
        parsed_response = extract_answer_letter(response, index2ans)
        return {
            "id": query.id,
            "query_uid": query.query_uid,
            "reasoning_type": query.reasoning_type,
            "demonstration_type": query.demonstration_type,
            "mode": mode,
            "model_label": model_label,
            "model_id": model_id,
            "total_frames": total_frames,
            "question": query.question,
            "options": list(query.options),
            "index2ans": index2ans,
            "gt_letter": query.gt_letter,
            "response": response,
            "parsed_response": parsed_response,
            "all_choices": all_choices,
        }
    finally:
        if owns_client:
            close = getattr(client, "close", None)
            if callable(close):
                close()


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def _close_client(client) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        close()


def main() -> None:
    args = parse_args()

    tomato_root = Path(args.tomato_root).resolve()
    load_env_file(tomato_root / ".env")
    load_env_file(Path.cwd() / ".env")

    reasoning_types = validate_choices(args.reasoning_type, REASONING_TYPES, "reasoning_type")
    demonstration_types = validate_choices(
        args.demonstration_type, DEMONSTRATION_TYPES, "demonstration_type"
    )

    queries = load_queries(
        tomato_root=tomato_root,
        reasoning_types=reasoning_types,
        demonstration_types=demonstration_types,
        limit=args.limit,
    )

    prompt_builder, annotate_frames, _include_frame_labels = _mode_settings(args.mode)

    if args.dry_run:
        if not queries:
            raise ValueError("No queries matched the selected filters.")

        first_query = queries[0]
        video_path = first_query.video_path(tomato_root)
        _, prompt, _, _ = prompt_builder(
            question=first_query.question,
            options=first_query.options,
            num_frames=args.total_frames,
        )
        if video_path.exists():
            frames = sample_video_frames(
                video_path=video_path,
                total_frames=args.total_frames,
                annotate=annotate_frames,
            )
            print(f"Dry-run validated {len(frames)} frames for query {first_query.id}.")
        else:
            print(
                f"Dry-run prompt preview for query {first_query.id}. "
                f"Video is missing at {video_path}, so frame decoding was skipped."
            )
        print(prompt)
        return

    _ensure_videos_present(tomato_root, queries)

    output_file = (
        Path(args.output_root).resolve()
        / "tomato"
        / args.mode
        / str(args.total_frames)
        / f"{args.model_label}.jsonl"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = _load_existing_ids(output_file)
    pending_queries = [query for query in queries if query.query_uid not in completed_ids]

    if not pending_queries:
        print(f"No pending queries. Existing results already cover {output_file}")
        return

    print(f"Output file: {output_file}")
    print(f"Pending queries: {len(pending_queries)} / {len(queries)}")

    model_id = resolve_model_id(args.model_label, args.mode, override=args.model_id)

    if args.workers <= 1:
        client = create_client()
        try:
            for query in tqdm(pending_queries, desc=f"{args.model_label}:{args.mode}"):
                record = _run_single_query(
                    query=query,
                    tomato_root=tomato_root,
                    mode=args.mode,
                    model_label=args.model_label,
                    model_id=model_id,
                    total_frames=args.total_frames,
                    max_tokens=args.max_tokens,
                    client=client,
                )
                _append_jsonl(output_file, record)

                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
        finally:
            _close_client(client)
        return

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run_single_query,
                query,
                tomato_root,
                args.mode,
                args.model_label,
                model_id,
                args.total_frames,
                args.max_tokens,
            ): query.id
            for query in pending_queries
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"{args.model_label}:{args.mode}"):
            record = future.result()
            _append_jsonl(output_file, record)


if __name__ == "__main__":
    main()
