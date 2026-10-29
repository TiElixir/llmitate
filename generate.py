"""Ollama client: history in, a burst of separate messages out."""

from __future__ import annotations

from typing import Any

import requests

from transcript import build_prompt, parse_reply


def generate_burst(
    history: list[dict[str, Any]],
    cfg: dict[str, Any],
    temperature: float | None = None,
    retries: int = 3,
) -> list[str]:
    """history = [{role: me|them, text, ts}], newest last. Returns the target's next messages."""
    prompt = build_prompt(history, cfg)
    options = {
        "temperature": cfg["temperature"] if temperature is None else temperature,
        "top_p": cfg["top_p"],
        "min_p": cfg["min_p"],
        "repeat_penalty": cfg["repeat_penalty"],
        "num_ctx": cfg["num_ctx"],
        "num_predict": 300,
        "stop": [f"\n{cfg['my_alias']}:", "\n---"],
    }
    for _ in range(retries):
        resp = requests.post(
            f"{cfg['ollama_url']}/api/generate",
            json={"model": cfg["ollama_model_name"], "prompt": prompt, "raw": True, "stream": False, "options": options},
            timeout=180,
        )
        resp.raise_for_status()
        burst = parse_reply(resp.json().get("response", ""), cfg, cfg["max_burst"])
        if burst:
            return burst
    return []
