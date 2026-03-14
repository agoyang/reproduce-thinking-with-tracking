from __future__ import annotations

import re


ANSWER_PATTERNS = [
    r"answer\s*[:：]\s*[\(\[]?([A-Z])[\)\]]?",
    r"final answer\s*[:：]\s*[\(\[]?([A-Z])[\)\]]?",
    r"the correct answer is\s*[\(\[]?([A-Z])[\)\]]?",
    r"i choose\s*[\(\[]?([A-Z])[\)\]]?",
]


def extract_answer_letter(response: str, index2ans: dict[str, str]) -> str:
    if not response:
        return ""

    valid_choices = set(index2ans)
    stripped = response.strip()
    upper = stripped.upper().rstrip(".")
    if upper in valid_choices:
        return upper

    for letter, answer in index2ans.items():
        normalized_answer = answer.strip().casefold()
        if stripped.casefold() in {
            normalized_answer,
            f"{letter}. {answer}".casefold(),
            f"{letter}: {answer}".casefold(),
        }:
            return letter

    for pattern in ANSWER_PATTERNS:
        match = re.search(pattern, stripped, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).upper()
            if candidate in valid_choices:
                return candidate

    last_line = stripped.splitlines()[-1].strip()
    match = re.fullmatch(r"[\(\[]?([A-Za-z])[\)\].]?", last_line)
    if match:
        candidate = match.group(1).upper()
        if candidate in valid_choices:
            return candidate

    return ""
