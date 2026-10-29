#!/usr/bin/env python3
"""STEP 5 - Compare generated replies with the real ones on held-out sessions.

Prints distribution stats (length, burst size, emoji use, casing, punctuation, elongations,
unigram divergence) for real vs generated bursts, plus side-by-side samples.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Any

import requests

from generate import generate_burst
from transcript import is_placeholder
from utils import extract_emojis, load_config, read_jsonl, tokenize_words


def eval_points(sessions: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Every spot where the target starts a burst after a message from me.

    -> [{history: [...], actual: [texts]}]
    """
    flat = [m for s in sessions for m in s["messages"]]
    points = []
    for i, m in enumerate(flat):
        if m["role"] != "them" or is_placeholder(m["text"]) or i == 0 or flat[i - 1]["role"] != "me":
            continue
        actual = []
        for n in flat[i:]:
            if n["role"] != "them":
                break
            if not is_placeholder(n["text"]):
                actual.append(n["text"])
        points.append({"history": flat[:i], "actual": actual[: cfg["max_burst"]]})
    return points


def style_stats(bursts: list[list[str]]) -> dict[str, float]:
    msgs = [m for b in bursts for m in b]
    if not msgs:
        return {}
    pct = lambda pred: round(100 * sum(1 for m in msgs if pred(m)) / len(msgs), 1)
    return {
        "bursts": len(bursts),
        "messages": len(msgs),
        "burst_size_mean": round(st.mean(len(b) for b in bursts), 2),
        "chars_median": st.median(len(m) for m in msgs),
        "chars_mean": round(st.mean(len(m) for m in msgs), 1),
        "multiline_%": pct(lambda m: "\n" in m),
        "has_emoji_%": pct(lambda m: bool(extract_emojis(m))),
        "emoji_only_%": pct(lambda m: bool(extract_emojis(m)) and not re.search(r"[A-Za-z0-9]", m)),
        "starts_upper_%": pct(lambda m: m[:1].isupper()),
        "all_lowercase_%": pct(lambda m: m == m.lower() and bool(re.search(r"[a-z]", m))),
        "ends_punct_%": pct(lambda m: m[-1] in ".!?"),
        "has_question_%": pct(lambda m: "?" in m),
        "elongation_%": pct(lambda m: bool(re.search(r"([A-Za-z])\1{2,}", m))),
    }


def unigram_jsd(a: list[list[str]], b: list[list[str]]) -> float:
    ca = Counter(w for burst in a for m in burst for w in tokenize_words(m))
    cb = Counter(w for burst in b for m in burst for w in tokenize_words(m))
    na, nb = sum(ca.values()) or 1, sum(cb.values()) or 1
    jsd = 0.0
    for w in set(ca) | set(cb):
        p, q = ca[w] / na, cb[w] / nb
        m = (p + q) / 2
        jsd += 0.5 * (p * math.log2(p / m) if p else 0) + 0.5 * (q * math.log2(q / m) if q else 0)
    return round(jsd, 3)


def top_emojis(bursts: list[list[str]], n: int = 8) -> list[tuple[str, int]]:
    return Counter(e for b in bursts for m in b for e in extract_emojis(m)).most_common(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=100, help="held-out contexts to replay")
    ap.add_argument("--show", type=int, default=8, help="side-by-side examples to print")
    args = ap.parse_args()
    cfg = load_config()
    out = Path(cfg["output_dir"])
    points = eval_points(read_jsonl(out / "val_sessions.jsonl"), cfg)
    random.seed(0)
    points = random.sample(points, min(args.samples, len(points)))
    print(f"Replaying {len(points)} held-out contexts through '{cfg['ollama_model_name']}' ...")

    real, fake = [], []
    for i, p in enumerate(points, 1):
        try:
            gen = generate_burst(p["history"], cfg)
        except requests.RequestException as exc:
            raise SystemExit(f"Ollama request failed: {exc}")
        real.append(p["actual"])
        fake.append(gen)
        if i % 10 == 0:
            print(f"  {i}/{len(points)}")

    rs, fs = style_stats(real), style_stats([g for g in fake if g])
    print(f"\n{'metric':20s}{'real':>10s}{'generated':>12s}")
    for k in rs:
        print(f"{k:20s}{rs[k]:>10}{fs.get(k, '-'):>12}")
    print(f"\nunigram JSD (0 = identical): {unigram_jsd(real, fake)}")
    print(f"top emojis real: {top_emojis(real)}\ntop emojis gen:  {top_emojis(fake)}")

    print("\n=== samples ===")
    for p, g in list(zip(points, fake))[: args.show]:
        ctx = " | ".join(f"{m['role']}: {m['text']}" for m in p["history"][-3:])
        print(f"\nCONTEXT: {ctx}\nREAL: {p['actual']}\nGEN:  {g}")

    with open(out / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump({"real": rs, "generated": fs, "jsd": unigram_jsd(real, fake), "samples": [
            {"actual": p["actual"], "generated": g} for p, g in zip(points, fake)]}, f, indent=2, ensure_ascii=False)
    print(f"\nReport -> {out / 'eval_report.json'}")


if __name__ == "__main__":
    main()
