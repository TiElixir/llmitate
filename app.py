#!/usr/bin/env python3
"""STEP 6 - Chat UI (Streamlit) with a Turing test. Run: streamlit run app.py"""

from __future__ import annotations

import random
import time
from pathlib import Path

import requests
import streamlit as st

from evaluate import eval_points
from generate import generate_burst
from utils import load_config, read_jsonl

cfg = load_config()
me, them = cfg["my_alias"], cfg["target_alias"]


def now_ms() -> int:
    return int(time.time() * 1000)


def bubble(role: str, text: str) -> None:
    with st.chat_message("user" if role == "me" else "assistant"):
        st.text(text)


def chat_mode(temperature: float, hold: bool, typing: bool) -> None:
    st.title(f"Chatting with {them}")
    st.session_state.setdefault("history", [])
    history = st.session_state.history

    with st.sidebar:
        reply_now = hold and st.button("Let her reply")
        regen = st.button("Regenerate reply")
        if st.button("New chat"):
            st.session_state.history = []
            st.rerun()
    if regen:
        while history and history[-1]["role"] == "them":
            history.pop()

    for m in history:
        bubble(m["role"], m["text"])

    typed = st.chat_input("Message")
    if typed:
        history.append({"role": "me", "text": typed, "ts": now_ms()})
        bubble("me", typed)
    if not history or history[-1]["role"] != "me":
        return
    if (typed and not hold) or reply_now or regen:
        try:
            with st.spinner(f"{them} is typing..."):
                burst = generate_burst(history, cfg, temperature)
        except requests.RequestException as exc:
            st.error(f"Ollama error: {exc}")
            return
        for text in burst:
            if typing:
                time.sleep(min(0.6 + len(text) * 0.035, 4.0))
            history.append({"role": "them", "text": text, "ts": now_ms()})
            bubble("them", text)


def new_trial(points: list[dict], temperature: float) -> dict | None:
    for _ in range(10):
        p = random.choice(points)
        if not p["actual"]:
            continue
        fake = generate_burst(p["history"], cfg, temperature)
        if fake:
            return {"context": p["history"][-8:], "real": p["actual"], "fake": fake, "real_is_a": random.random() < 0.5, "answer": None}
    return None


def turing_mode(temperature: float) -> None:
    st.title("Which one is really her?")
    path = Path(cfg["output_dir"]) / "val_sessions.jsonl"
    if not path.exists():
        st.error("Run build_dataset.py first (needs val_sessions.jsonl).")
        return
    points = eval_points(read_jsonl(path), cfg)
    st.session_state.setdefault("score", [0, 0])
    trial = st.session_state.get("trial")
    if trial is None or st.sidebar.button("Skip / next trial"):
        try:
            trial = st.session_state.trial = new_trial(points, temperature)
        except requests.RequestException as exc:
            st.error(f"Ollama error: {exc}")
            return
    if trial is None:
        st.error("Could not generate a trial.")
        return

    correct, total = st.session_state.score
    st.sidebar.metric("Correct", f"{correct}/{total}", f"{100 * correct // total}%" if total else None)
    for m in trial["context"]:
        bubble(m["role"], m["text"])
    a, b = (trial["real"], trial["fake"]) if trial["real_is_a"] else (trial["fake"], trial["real"])
    col_a, col_b = st.columns(2)
    for col, label, msgs in ((col_a, "A", a), (col_b, "B", b)):
        with col:
            st.subheader(label)
            for t in msgs:
                st.text(t)
    if trial["answer"] is None:
        c1, c2 = st.columns(2)
        guess = "A" if c1.button("A is real") else "B" if c2.button("B is real") else None
        if guess:
            trial["answer"] = guess
            ok = (guess == "A") == trial["real_is_a"]
            st.session_state.score = [correct + ok, total + 1]
            st.rerun()
    else:
        ok = (trial["answer"] == "A") == trial["real_is_a"]
        st.success("Correct" if ok else f"Wrong: {'A' if trial['real_is_a'] else 'B'} was real")
        if st.button("Next trial"):
            st.session_state.trial = None
            st.rerun()


def main() -> None:
    st.set_page_config(page_title=f"llmitate: {them}", page_icon="💬")
    with st.sidebar:
        mode = st.radio("Mode", ["Chat", "Turing test"])
        temperature = st.slider("Temperature", 0.3, 1.3, float(cfg["temperature"]), 0.05)
        hold = st.checkbox("Hold reply (send several messages first)", value=False)
        typing = st.checkbox("Typing delay", value=bool(cfg["typing_delay"]))
    chat_mode(temperature, hold, typing) if mode == "Chat" else turing_mode(temperature)


main()
