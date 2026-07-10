#!/usr/bin/env python3
"""
STEP 3 — Build fine-tuning dataset → train.jsonl / val.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

from utils import (
    chat_role,
    detect_pii,
    ensure_dir,
    group_into_turns,
    load_config,
    read_jsonl,
    stratified_split,
    timestamp_to_period,
    write_jsonl,
)

SYSTEM_PROMPT = (
    "You are chatting in an Instagram DM. Reply exactly as the other person would — "
    "same slang, punctuation, emoji habits, and message length. "
    "Never act like an AI assistant. Stay in character."
)


def format_llama_chat(messages: list[dict[str, str]], system: str) -> str:
    """Llama 3.1 Instruct chat template."""
    parts = [
        "<|begin_of_text|>",
        "<|start_header_id|>system<|end_header_id|>\n\n",
        f"{system}<|eot_id|>",
    ]
    for msg in messages:
        role = msg["role"]
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n")
        parts.append(f"{msg['content']}<|eot_id|>")
    parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(parts)


def build_examples(
    turns: list[dict],
    my_sender: str,
    target_sender: str,
    context_turns: int,
    min_completion_chars: int,
    persona_summary: str,
) -> tuple[list[dict], list[dict]]:
    examples: list[dict] = []
    pii_flags: list[dict] = []

    system = SYSTEM_PROMPT
    if persona_summary:
        system = f"{SYSTEM_PROMPT}\n\nStyle notes: {persona_summary}"

    for idx in range(len(turns)):
        turn = turns[idx]
        if turn["sender"] != target_sender:
            continue

        completion = turn["text"].strip()
        if len(completion) < min_completion_chars:
            continue

        pii_hits = detect_pii(completion)
        for prior in turns[max(0, idx - context_turns) : idx]:
            pii_hits.extend(detect_pii(prior["text"]))
        pii_hits = sorted(set(pii_hits))

        if pii_hits:
            pii_flags.append(
                {
                    "example_index": len(examples),
                    "completion": completion,
                    "pii_flags": pii_hits,
                    "timestamp": turn["timestamp"],
                    "period": timestamp_to_period(turn["timestamp"]),
                }
            )

        context_slice = turns[max(0, idx - context_turns) : idx]
        if not context_slice:
            continue

        chat_messages: list[dict[str, str]] = []
        for ctx_turn in context_slice:
            role = chat_role(ctx_turn["sender"], my_sender, target_sender)
            chat_messages.append({"role": role, "content": ctx_turn["text"]})

        # Ensure conversation ends with user (me) before assistant completion
        if chat_messages[-1]["role"] == "assistant":
            # Target replied last in context — still valid for multi-turn
            pass

        text = format_llama_chat(chat_messages, system)
        examples.append(
            {
                "text": text,
                "completion": completion,
                "period": timestamp_to_period(turn["timestamp"]),
                "context_turns": len(context_slice),
                "pii_flags": pii_hits,
            }
        )

    return examples, pii_flags


def to_training_record(example: dict) -> dict:
    return {"text": example["text"] + example["completion"] + "<|eot_id|>"}


def main() -> None:
    cfg = load_config()
    output_dir = ensure_dir(cfg["output_dir"])
    conversation_path = output_dir / "conversation.jsonl"
    profile_path = output_dir / "persona_profile.json"

    target_sender = cfg["target_sender"]
    my_sender = cfg["my_sender"]
    gap = cfg.get("turn_gap_seconds", 60)
    context_turns = cfg.get("context_messages", 6)
    train_ratio = cfg.get("train_split", 0.95)
    min_chars = cfg.get("min_completion_chars", 1)

    persona_summary = ""
    if profile_path.exists():
        with open(profile_path, encoding="utf-8") as f:
            persona = json.load(f)
            persona_summary = persona.get("system_prompt_summary", "")

    messages = read_jsonl(conversation_path)
    turns = group_into_turns(messages, gap_seconds=gap)
    examples, pii_flags = build_examples(
        turns,
        my_sender=my_sender,
        target_sender=target_sender,
        context_turns=context_turns,
        min_completion_chars=min_chars,
        persona_summary=persona_summary,
    )

    train_examples, val_examples = stratified_split(examples, train_ratio=train_ratio)

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    pii_path = output_dir / "pii_review.jsonl"
    val_pairs_path = output_dir / "val_pairs.jsonl"

    write_jsonl(train_path, [to_training_record(e) for e in train_examples])
    write_jsonl(val_path, [to_training_record(e) for e in val_examples])
    write_jsonl(pii_path, pii_flags)

    # Human-readable pairs for evaluation
    val_pairs = [
        {
            "context": e["text"],
            "actual_reply": e["completion"],
            "period": e["period"],
            "pii_flags": e.get("pii_flags", []),
        }
        for e in val_examples
    ]
    write_jsonl(val_pairs_path, val_pairs)

    flagged = sum(1 for e in examples if e.get("pii_flags"))
    print(f"Dataset built:")
    print(f"  Total turns:         {len(turns):,}")
    print(f"  Training examples:   {len(train_examples):,} -> {train_path}")
    print(f"  Validation examples: {len(val_examples):,} -> {val_path}")
    print(f"  PII-flagged:         {flagged:,} -> {pii_path}")
    print(f"  Val pairs (eval):    {len(val_pairs):,} -> {val_pairs_path}")

    if pii_flags:
        print(f"\nWARNING: Review {pii_path} before training ({len(pii_flags)} examples flagged).")
        print("   Re-run after redacting sensitive messages in conversation.jsonl if needed.")


if __name__ == "__main__":
    main()
