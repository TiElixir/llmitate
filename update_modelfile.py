#!/usr/bin/env python3
"""Inject persona_profile.json summary into Modelfile."""

from __future__ import annotations

import json
from pathlib import Path

from utils import load_config, summarize_persona_for_prompt


def main() -> None:
    cfg = load_config()
    profile_path = Path(cfg["output_dir"]) / "persona_profile.json"
    modelfile = Path("Modelfile")

    if not profile_path.exists():
        raise FileNotFoundError(f"Run build_persona_profile.py first. Missing {profile_path}")

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    summary = profile.get("system_prompt_summary") or summarize_persona_for_prompt(profile)

    text = modelfile.read_text(encoding="utf-8")
    if "{{PERSONA_SUMMARY}}" in text:
        text = text.replace("{{PERSONA_SUMMARY}}", summary)
    else:
        # Replace existing Style profile block between markers if re-running
        start = text.find("Style profile:\n")
        if start != -1:
            end = text.find('"""', start)
            if end != -1:
                text = text[: start + len("Style profile:\n")] + summary + "\n" + text[end:]

    modelfile.write_text(text, encoding="utf-8")
    print(f"Modelfile updated with persona summary ({len(summary)} chars)")


if __name__ == "__main__":
    main()
