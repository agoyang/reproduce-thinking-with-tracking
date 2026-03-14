from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REASONING_TYPES = [
    "count",
    "direction",
    "rotation",
    "shape&trend",
    "velocity&frequency",
    "visual_cues",
]

DEMONSTRATION_TYPES = [
    "human",
    "object",
    "simulated",
]


@dataclass(frozen=True)
class TomatoQuery:
    id: str
    reasoning_type: str
    demonstration_type: str
    key: str
    question: str
    options: tuple[str, ...]
    answer_index: int

    @property
    def gt_letter(self) -> str:
        return chr(65 + self.answer_index)

    @property
    def query_uid(self) -> str:
        return f"{self.reasoning_type}:{self.id}"

    def video_path(self, tomato_root: Path) -> Path:
        return tomato_root / "videos" / self.demonstration_type / f"{self.key}.mp4"


def validate_choices(raw_value: str, valid_choices: Iterable[str], input_name: str) -> list[str]:
    valid = list(valid_choices)
    if raw_value == "ALL":
        return valid

    selected = [item.strip() for item in raw_value.split(",") if item.strip()]
    invalid = [item for item in selected if item not in valid]
    if invalid:
        raise ValueError(
            f"Invalid {input_name}: {', '.join(invalid)}. "
            f"Valid choices are: {', '.join(valid + ['ALL'])}"
        )
    return selected


def load_queries(
    tomato_root: str | Path,
    reasoning_types: list[str],
    demonstration_types: list[str],
    limit: int | None = None,
) -> list[TomatoQuery]:
    root = Path(tomato_root)
    queries: list[TomatoQuery] = []

    for reasoning_type in reasoning_types:
        dataset_path = root / "data" / f"{reasoning_type}.json"
        dataset = json.loads(dataset_path.read_text())

        for id_, qa in dataset.items():
            demonstration_type = qa["demonstration_type"]
            if demonstration_type not in demonstration_types:
                continue

            queries.append(
                TomatoQuery(
                    id=id_,
                    reasoning_type=reasoning_type,
                    demonstration_type=demonstration_type,
                    key=qa["key"],
                    question=qa["question"],
                    options=tuple(qa["options"]),
                    answer_index=qa["answer"],
                )
            )

    queries.sort(key=lambda item: (item.reasoning_type, item.demonstration_type, item.id))

    if limit is not None:
        return queries[:limit]
    return queries
