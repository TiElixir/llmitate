"""Shared helpers for the llmitate pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import regex
import yaml

PII_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")),
    ("long_number", re.compile(r"\b\d{10,}\b")),
    ("password_mention", re.compile(r"\b(password|passwd|otp|pin)\b", re.I)),
]


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fix_mojibake(text: str) -> str:
    """Instagram exports UTF-8 bytes as Latin-1 code points; undo that."""
    if not text:
        return text
    try:
        return text.encode("latin1").decode("utf8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return text


def fix_value(value: Any) -> Any:
    if isinstance(value, str):
        return fix_mojibake(value)
    if isinstance(value, list):
        return [fix_value(v) for v in value]
    if isinstance(value, dict):
        return {k: fix_value(v) for k, v in value.items()}
    return value


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, records: list[Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def detect_pii(text: str) -> list[str]:
    return [label for label, pattern in PII_PATTERNS if pattern.search(text)]


def extract_emojis(text: str) -> list[str]:
    """Emoji as whole grapheme clusters, so ZWJ sequences and skin tones stay intact."""
    return [g for g in regex.findall(r"\X", text) if regex.search(r"\p{Extended_Pictographic}", g)]


def tokenize_words(text: str) -> list[str]:
    return [w.lower() for w in regex.findall(r"[\p{L}']+", text)]
