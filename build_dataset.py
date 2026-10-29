#!/usr/bin/env python3
"""STEP 2 - Build training windows from conversation.jsonl.

The whole chat becomes one transcript (see transcript.py), cut into overlapping windows
of ~window_chars. Each message is trained exactly once: a window's first half overlaps the
previous window and is context only. Validation is the chronologically last slice of
sessions, so nothing held out leaks into training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transcript import _parts, build_segments, messages_to_lines
from utils import detect_pii, ensure_dir, load_config, read_jsonl, write_jsonl


def line_size(line: dict[str, Any], cfg: dict[str, Any]) -> int:
    return sum(len(p) for p in _parts(line, cfg))


def make_windows(lines: list[dict[str, Any]], lo: int, hi: int, cfg: dict[str, Any]) -> list[tuple[int, int, int]]:
    """-> [(start, end, train_from)] over lines[lo:hi]."""
    budget = cfg["window_chars"]
    windows: list[tuple[int, int, int]] = []
    s, train_from = lo, lo
    while s < hi:
        used = 0 if lines[s]["kind"] == "header" else line_size({"kind": "header", "ts": lines[s]["ts"]}, cfg)
        e = s
        while e < hi and (e == s or used + line_size(lines[e], cfg) <= budget):
            used += line_size(lines[e], cfg)
            e += 1
        windows.append((s, e, train_from))
        if e >= hi:
            break
        train_from = e
        acc, s2 = 0, e
        while s2 > s + 1 and acc + line_size(lines[s2 - 1], cfg) <= budget // 2:
            s2 -= 1
            acc += line_size(lines[s2], cfg)
        s = s2
    return windows


def to_records(lines: list[dict[str, Any]], lo: int, hi: int, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for s, e, tf in make_windows(lines, lo, hi, cfg):
        segs = build_segments(lines, s, e, tf, cfg)
        if any(flag for _, flag in segs):
            records.append({"segments": [[t, f] for t, f in segs]})
    return records


def split_point(lines: list[dict[str, Any]], val_fraction: float) -> int:
    """Index of the session header where validation starts (by message count)."""
    total = sum(1 for l in lines if l["kind"] != "header")
    target, seen = max(1, int(total * val_fraction)), 0
    for i in range(len(lines) - 1, -1, -1):
        if lines[i]["kind"] != "header":
            seen += 1
        elif seen >= target:
            return i
    return len(lines)


def show_sample(records: list[dict[str, Any]], n_chars: int = 900) -> None:
    rec = records[len(records) // 2]["segments"]
    out, used = [], 0
    for text, flag in rec:
        piece = text[: max(0, n_chars - used)]
        used += len(piece)
        out.append(f"⟦{piece}⟧" if flag and piece else piece)
        if used >= n_chars:
            break
    print("\n--- sample window (⟦trained⟧ spans marked) ---")
    print("".join(out))
    print("--- end sample ---\n")


def main() -> None:
    cfg = load_config()
    out = ensure_dir(cfg["output_dir"])
    messages = read_jsonl(out / "conversation.jsonl")
    lines = messages_to_lines(messages, cfg["session_gap_minutes"])
    split = split_point(lines, cfg["val_fraction"])

    train = to_records(lines, 0, split, cfg)
    val = to_records(lines, split, len(lines), cfg) if split < len(lines) else []
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)

    # Held-out sessions as plain messages, for evaluate.py and the app's Turing test.
    sessions: list[list[dict[str, Any]]] = []
    for line in lines[split:]:
        if line["kind"] == "header":
            sessions.append([])
        else:
            sessions[-1].append({"role": line["kind"], "text": line["text"], "ts": line["ts"]})
    write_jsonl(out / "val_sessions.jsonl", [{"messages": s} for s in sessions])

    flagged = [
        {"ts": m["ts"], "text": m["text"], "flags": detect_pii(m["text"])}
        for m in messages
        if m["role"] == "them" and not m.get("media") and detect_pii(m["text"])
    ]
    write_jsonl(out / "pii_review.jsonl", flagged)

    trained_chars = sum(len(t) for r in train for t, f in r["segments"] if f)
    n_sessions = sum(1 for l in lines if l["kind"] == "header")
    print(f"Sessions: {n_sessions:,} (val: {len(sessions):,}, starting {Path(out / 'val_sessions.jsonl')})")
    print(f"Train windows: {len(train):,}   Val windows: {len(val):,}   Trained chars: {trained_chars:,}")
    print(f"PII-flagged target messages: {len(flagged):,} -> {out / 'pii_review.jsonl'} (review before training)")
    if train:
        show_sample(train)


if __name__ == "__main__":
    main()
