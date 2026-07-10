#!/usr/bin/env python3
"""
STEP 2 — Build persona profile → persona_profile.json
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import regex

from utils import (
    ensure_dir,
    group_into_turns,
    load_config,
    read_jsonl,
    summarize_persona_for_prompt,
)


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "shall", "can", "i", "you",
    "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his",
    "its", "our", "their", "this", "that", "these", "those", "what", "which", "who", "whom",
    "am", "im", "ur", "u", "r", "yea", "yeah", "yes", "no", "not", "so", "if", "then", "than",
    "too", "very", "just", "like", "know", "think", "dont", "don't", "cant", "can't", "wont",
    "won't", "im", "ive", "youre", "you've", "its", "that's", "thats", "gonna", "wanna",
}

SLANG_CANDIDATES = re.compile(
    r"\b(?:lmao+|lol+|ikr|fr fr|fr|ngl|tbh|idk|idek|idc|idm|smh|omg|omfg|"
    r"bruh|bro|nah|yep|yup|hehe+|haha+|haa+|okayy+|okkk+|suree+|yeaaa+|"
    r"uhh+|umm+|hmm+|aww+|aw+|damn|shit|wtf|wth|lmk|ttyl|gn|gm|wyd|wya|"
    r"ily|ilysm|ty|thx|pls|plz|bc|cuz|cos|rn|tmr|tmrw|ig|ik|ohh+|ahh+)\b",
    re.I,
)

FILLER_PATTERNS = [
    "like", "literally", "basically", "actually", "honestly", "anyway", "anyways",
    "umm", "uhh", "hmm", "idk", "idek", "well", "so", "okay", "ok", "yeah", "yea",
]


def tokenize_words(text: str) -> list[str]:
    return [w.lower() for w in regex.findall(r"\p{L}+", text) if len(w) > 1]


def extract_emojis(text: str) -> list[str]:
    return regex.findall(r"\p{Extended_Pictographic}", text)


def analyze_punctuation(messages: list[str]) -> dict:
    total = len(messages)
    if total == 0:
        return {}

    lowercase_only = 0
    no_terminal_punct = 0
    ellipsis_heavy = 0
    exclamation_heavy = 0
    question_heavy = 0
    all_caps_words = 0

    for text in messages:
        stripped = text.strip()
        if stripped and stripped == stripped.lower():
            lowercase_only += 1
        if stripped and stripped[-1] not in ".!?":
            no_terminal_punct += 1
        if stripped.count("...") >= 1 or stripped.count("..") >= 2:
            ellipsis_heavy += 1
        if stripped.count("!") >= 2:
            exclamation_heavy += 1
        if stripped.count("?") >= 2:
            question_heavy += 1
        if regex.search(r"\b[A-Z]{2,}\b", text):
            all_caps_words += 1

    def pct(n: int) -> float:
        return round(100 * n / total, 1)

    return {
        "lowercase_only_pct": pct(lowercase_only),
        "no_terminal_punct_pct": pct(no_terminal_punct),
        "ellipsis_heavy_pct": pct(ellipsis_heavy),
        "exclamation_heavy_pct": pct(exclamation_heavy),
        "question_heavy_pct": pct(question_heavy),
        "all_caps_words_pct": pct(all_caps_words),
        "samples": {
            "lowercase_only": lowercase_only,
            "no_terminal_punct": no_terminal_punct,
            "ellipsis_heavy": ellipsis_heavy,
        },
    }


def top_openers_closers(messages: list[str], n: int = 15) -> tuple[list[dict], list[dict]]:
    opener_counter: Counter[str] = Counter()
    closer_counter: Counter[str] = Counter()

    for text in messages:
        words = text.strip().split()
        if not words:
            continue
        opener = " ".join(words[: min(3, len(words))]).lower()
        opener_counter[opener] += 1

        if len(words) >= 2:
            closer = " ".join(words[-min(3, len(words)) :]).lower()
            closer_counter[closer] += 1

    openers = [{"phrase": p, "count": c} for p, c in opener_counter.most_common(n)]
    closers = [{"phrase": p, "count": c} for p, c in closer_counter.most_common(n)]
    return openers, closers


def extract_slang(messages: list[str]) -> list[dict]:
    counter: Counter[str] = Counter()
    for text in messages:
        for match in SLANG_CANDIDATES.finditer(text):
            counter[match.group(0).lower()] += 1
    return [{"phrase": p, "count": c} for p, c in counter.most_common(40)]


def extract_fillers(messages: list[str]) -> list[dict]:
    counter: Counter[str] = Counter()
    for text in messages:
        words = set(tokenize_words(text))
        for filler in FILLER_PATTERNS:
            if filler in words:
                counter[filler] += 1
    return [{"word": w, "count": c} for w, c in counter.most_common()]


def build_profile(target_messages: list[dict], turns: list[dict]) -> dict:
    texts = [m["text"] for m in target_messages]
    char_lengths = [len(t) for t in texts]
    word_lengths = [len(tokenize_words(t)) for t in texts]
    turn_counts = [t["message_count"] for t in turns]

    word_counter: Counter[str] = Counter()
    emoji_counter: Counter[str] = Counter()
    for text in texts:
        for word in tokenize_words(text):
            if word not in STOPWORDS:
                word_counter[word] += 1
        for emoji in extract_emojis(text):
            emoji_counter[emoji] += 1

    openers, closers = top_openers_closers(texts)
    slang = extract_slang(texts)
    fillers = extract_fillers(texts)

    multi_msg_turns = sum(1 for c in turn_counts if c > 1)
    turn_total = len(turn_counts) or 1

    return {
        "message_stats": {
            "total_messages": len(texts),
            "total_turns": len(turns),
            "avg_chars": round(sum(char_lengths) / len(char_lengths), 1) if char_lengths else 0,
            "median_chars": sorted(char_lengths)[len(char_lengths) // 2] if char_lengths else 0,
            "avg_words": round(sum(word_lengths) / len(word_lengths), 1) if word_lengths else 0,
            "median_words": sorted(word_lengths)[len(word_lengths) // 2] if word_lengths else 0,
            "avg_messages_per_turn": round(sum(turn_counts) / turn_total, 2),
            "multi_message_turn_pct": round(100 * multi_msg_turns / turn_total, 1),
        },
        "top_words": [{"word": w, "count": c} for w, c in word_counter.most_common(50)],
        "top_emojis": [{"emoji": e, "count": c} for e, c in emoji_counter.most_common(30)],
        "punctuation_habits": analyze_punctuation(texts),
        "common_openers": openers,
        "common_closers": closers,
        "filler_words": fillers,
        "slang_abbreviations": slang,
    }


def main() -> None:
    cfg = load_config()
    output_dir = ensure_dir(cfg["output_dir"])
    conversation_path = output_dir / "conversation.jsonl"
    profile_path = output_dir / "persona_profile.json"

    target_sender = cfg["target_sender"]
    gap = cfg.get("turn_gap_seconds", 60)

    messages = read_jsonl(conversation_path)
    target_messages = [m for m in messages if m["sender"] == target_sender]
    if not target_messages:
        raise ValueError(f"No messages found for target_sender='{target_sender}'")

    turns = group_into_turns(messages, gap_seconds=gap)
    target_turns = [t for t in turns if t["sender"] == target_sender]

    profile = build_profile(target_messages, target_turns)
    profile["target_sender"] = target_sender
    profile["system_prompt_summary"] = summarize_persona_for_prompt(profile)

    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    print(f"Persona profile saved -> {profile_path}")
    stats = profile["message_stats"]
    print(f"  Target messages: {stats['total_messages']:,}")
    print(f"  Avg length: {stats['avg_chars']} chars / {stats['avg_words']} words")
    print(f"  Multi-msg turns: {stats['multi_message_turn_pct']}%")
    print(f"  Top emoji count (1st): {profile['top_emojis'][0]['count'] if profile['top_emojis'] else 0}")
    print(f"  Profile summary length: {len(profile['system_prompt_summary'])} chars")


if __name__ == "__main__":
    main()
