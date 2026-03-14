from __future__ import annotations

import os
from typing import Any
from typing import Iterable

DEFAULT_ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_TIMEOUT_SECONDS = 180.0
CONNECT_TIMEOUT_SECONDS = 20.0
READ_TIMEOUT_SECONDS = 180.0
WRITE_TIMEOUT_SECONDS = 60.0

API_KEY_ENV_NAMES = (
    "ARK_API_KEY",
    "VOLCENGINE_API_KEY",
    "SEED_API_KEY",
)

BASE_URL_ENV_NAMES = (
    "ARK_BASE_URL",
    "VOLCENGINE_BASE_URL",
)

MODEL_ID_ENV_BY_MODE = {
    ("seed2.0-mini", "plain"): "SEED20_MINI_MODEL_ID",
    ("seed2.0-mini", "thinking_with_tracking_bbox"): "SEED20_MINI_TRACKING_BBOX_MODEL_ID",
}


def _first_present_env(names: Iterable[str]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def create_client():
    import httpx
    from openai import OpenAI

    api_key = _first_present_env(API_KEY_ENV_NAMES)
    if not api_key:
        candidates = ", ".join(API_KEY_ENV_NAMES)
        raise RuntimeError(f"Missing Seed API key. Set one of: {candidates}")

    base_url = _first_present_env(BASE_URL_ENV_NAMES) or DEFAULT_ARK_BASE_URL
    timeout = httpx.Timeout(
        timeout=DEFAULT_TIMEOUT_SECONDS,
        connect=CONNECT_TIMEOUT_SECONDS,
        read=READ_TIMEOUT_SECONDS,
        write=WRITE_TIMEOUT_SECONDS,
    )
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=0,
        http_client=httpx.Client(
            timeout=timeout,
            trust_env=False,
        ),
    )


def resolve_model_id(model_label: str, mode: str, override: str | None = None) -> str:
    if override:
        return override

    env_name = MODEL_ID_ENV_BY_MODE.get((model_label, mode))
    if env_name:
        value = os.environ.get(env_name)
        if value:
            return value

    if mode == "thinking_with_tracking_bbox":
        fallback = os.environ.get("SEED20_MINI_MODEL_ID")
        if fallback:
            return fallback

    generic = os.environ.get("SEED_MODEL_ID")
    if generic:
        return generic

    readable = env_name or "SEED20_MINI_MODEL_ID"
    raise RuntimeError(
        f"Missing model id for {model_label} in {mode} mode. "
        f"Set --model-id, {readable}, or SEED_MODEL_ID."
    )


def _message_content(prompt: str, base64_frames: list[str], include_frame_labels: bool) -> list[dict]:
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


def _extract_text(response) -> str:
    content = response.choices[0].message.content
    if isinstance(content, str):
        return content

    chunks: list[str] = []
    for item in content or []:
        if isinstance(item, str):
            chunks.append(item)
        elif isinstance(item, dict) and item.get("type") == "text":
            chunks.append(item.get("text", ""))
        elif hasattr(item, "type") and getattr(item, "type") == "text":
            chunks.append(getattr(item, "text", ""))

    return "\n".join(chunk for chunk in chunks if chunk).strip()


def generate_completion(
    client: Any,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    base64_frames: list[str],
    include_frame_labels: bool = False,
    max_tokens: int = 1024,
) -> str:
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": _message_content(
                    prompt=user_prompt,
                    base64_frames=base64_frames,
                    include_frame_labels=include_frame_labels,
                ),
            },
        ],
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
    )
    return _extract_text(response)
