from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests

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
from .seed_client import resolve_model_id
from .video_utils import sample_video_frames


SUPPORTED_MODEL_LABELS = ["seed2.0-mini"]
SUPPORTED_MODES = ["plain", "thinking_with_tracking_bbox"]
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}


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
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--poll-interval", type=int, default=15)
    parser.add_argument("--completion-window", type=str, default="24h")
    return parser.parse_args()


def _prompt_builder(mode: str):
    if mode == "plain":
        return build_plain_prompt
    if mode == "thinking_with_tracking_bbox":
        return build_tracking_bbox_prompt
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
        raise FileNotFoundError(
            "TOMATO videos are missing. "
            f"Expected at least: {missing[0]}. "
            "Download the official videos and unzip them under TOMATO/videos/."
        )


def _build_message_content(prompt: str, base64_frames: list[str], include_frame_labels: bool) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for frame_index, base64_frame in enumerate(base64_frames, start=1):
        if include_frame_labels:
            content.append({"type": "text", "text": f"Frame {frame_index}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_frame}"},
            }
        )
    return content


def _extract_content_text(content) -> str:
    if isinstance(content, str):
        return content

    chunks: list[str] = []
    for item in content or []:
        if isinstance(item, str):
            chunks.append(item)
        elif isinstance(item, dict) and item.get("type") == "text":
            chunks.append(item.get("text", ""))
    return "\n".join(chunk for chunk in chunks if chunk).strip()


def _build_request(
    query: TomatoQuery,
    tomato_root: Path,
    mode: str,
    model_id: str,
    total_frames: int,
    max_tokens: int,
) -> tuple[dict, dict]:
    prompt_builder = _prompt_builder(mode)
    include_frame_labels = mode == "thinking_with_tracking_bbox"
    frames = sample_video_frames(
        video_path=query.video_path(tomato_root),
        total_frames=total_frames,
        annotate=False,
    )
    system_prompt, user_prompt, all_choices, index2ans = prompt_builder(
        question=query.question,
        options=query.options,
        num_frames=total_frames,
    )
    body = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": _build_message_content(
                    prompt=user_prompt,
                    base64_frames=frames,
                    include_frame_labels=include_frame_labels,
                ),
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    custom_id = query.query_uid
    request_line = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/chat/completions",
        "body": body,
    }
    context = {
        "id": query.id,
        "query_uid": query.query_uid,
        "reasoning_type": query.reasoning_type,
        "demonstration_type": query.demonstration_type,
        "question": query.question,
        "options": list(query.options),
        "index2ans": index2ans,
        "gt_letter": query.gt_letter,
        "all_choices": all_choices,
    }
    return request_line, context


def _to_jsonable(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _wait_for_batch_completion(client, batch_id: str, poll_interval: int):
    while True:
        batch = client.batches.retrieve(batch_id)
        batch_dict = _to_jsonable(batch)
        status = batch_dict["status"]
        print(f"Batch {batch_id} status: {status}")
        if status in TERMINAL_BATCH_STATUSES:
            return batch_dict
        time.sleep(poll_interval)


def _normalize_output_text(output_content) -> str:
    if isinstance(output_content, bytes):
        return output_content.decode("utf-8")
    if hasattr(output_content, "text"):
        return output_content.text
    return str(output_content)


def _upload_batch_input_file(base_url: str, api_key: str, input_path: Path) -> dict:
    with input_path.open("rb") as handle:
        response = requests.post(
            f"{base_url.rstrip('/')}/files",
            headers={"Authorization": f"Bearer {api_key}"},
            data={"purpose": "user_data"},
            files={"file": ("input.jsonl", handle, "text/plain")},
            timeout=300,
        )

    if response.status_code >= 400:
        if "file type not supported" in response.text:
            raise RuntimeError(
                "Ark's OpenAI-compatible Files API rejects this JSONL batch payload. "
                "The official Batch(Job) API requires TOS input/output locations and "
                "signed API requests, not only ARK_API_KEY."
            )
        raise RuntimeError(f"File upload failed: {response.status_code} {response.text}")
    return response.json()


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
    )
    _ensure_videos_present(tomato_root, queries)

    output_file = (
        Path(args.output_root).resolve()
        / "tomato"
        / args.mode
        / str(args.total_frames)
        / f"{args.model_label}.jsonl"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_ids(output_file)
    pending_queries = [query for query in queries if query.query_uid not in existing_ids][: args.batch_size]
    if not pending_queries:
        print(f"No pending queries for {output_file}")
        return

    model_id = resolve_model_id(args.model_label, args.mode, override=args.model_id)
    client = create_client()
    base_url = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
    api_key = os.environ["ARK_API_KEY"]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact_dir = (
        tomato_root
        / "batch_jobs"
        / args.mode
        / str(args.total_frames)
        / args.model_label
        / timestamp
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    input_path = artifact_dir / "input.jsonl"
    context_path = artifact_dir / "context.json"

    contexts: dict[str, dict] = {}
    with input_path.open("w") as input_handle:
        for query in pending_queries:
            request_line, context = _build_request(
                query=query,
                tomato_root=tomato_root,
                mode=args.mode,
                model_id=model_id,
                total_frames=args.total_frames,
                max_tokens=args.max_tokens,
            )
            contexts[query.query_uid] = context
            input_handle.write(json.dumps(request_line, ensure_ascii=True) + "\n")
    context_path.write_text(json.dumps(contexts, ensure_ascii=True, indent=2))

    uploaded_dict = _upload_batch_input_file(base_url=base_url, api_key=api_key, input_path=input_path)
    print(f"Uploaded batch input file: {uploaded_dict['id']}")

    batch = client.batches.create(
        input_file_id=uploaded_dict["id"],
        endpoint="/chat/completions",
        completion_window=args.completion_window,
    )
    batch_dict = _to_jsonable(batch)
    batch_id = batch_dict["id"]
    print(f"Created batch job: {batch_id}")

    final_batch = _wait_for_batch_completion(
        client=client,
        batch_id=batch_id,
        poll_interval=args.poll_interval,
    )
    (artifact_dir / "batch_status.json").write_text(json.dumps(final_batch, ensure_ascii=True, indent=2))

    if final_batch["status"] != "completed":
        raise RuntimeError(f"Batch job {batch_id} ended with status {final_batch['status']}")

    output_file_id = final_batch["output_file_id"]
    output_content = client.files.retrieve_content(output_file_id)
    output_text = _normalize_output_text(output_content)
    raw_output_path = artifact_dir / "output.jsonl"
    raw_output_path.write_text(output_text)

    output_lines = [json.loads(line) for line in output_text.splitlines() if line.strip()]
    by_custom_id = {line["custom_id"]: line for line in output_lines}

    with output_file.open("a") as result_handle:
        for query in pending_queries:
            context = contexts[query.query_uid]
            line = by_custom_id[query.query_uid]
            if line.get("error"):
                response_text = json.dumps(line["error"], ensure_ascii=True)
            else:
                body = line["response"]["body"]
                response_text = _extract_content_text(body["choices"][0]["message"]["content"])

            parsed_response = extract_answer_letter(response_text, context["index2ans"])
            result_handle.write(
                json.dumps(
                    {
                        "id": context["id"],
                        "query_uid": context["query_uid"],
                        "reasoning_type": context["reasoning_type"],
                        "demonstration_type": context["demonstration_type"],
                        "mode": args.mode,
                        "model_label": args.model_label,
                        "model_id": model_id,
                        "total_frames": args.total_frames,
                        "question": context["question"],
                        "options": context["options"],
                        "index2ans": context["index2ans"],
                        "gt_letter": context["gt_letter"],
                        "response": response_text,
                        "parsed_response": parsed_response,
                        "all_choices": context["all_choices"],
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    print(f"Wrote {len(pending_queries)} results to {output_file}")


if __name__ == "__main__":
    main()
