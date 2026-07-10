#!/usr/bin/env python3
"""
STEP 5 (Windows) — Merge LoRA adapter and export to GGUF via Unsloth.

Replaces convert_to_gguf.sh for Windows users.
Unsloth can export directly to GGUF without needing llama.cpp installed.

Usage:
    python convert_to_gguf.py
"""

from __future__ import annotations

import json
from pathlib import Path

from utils import load_config, summarize_persona_for_prompt


def main() -> None:
    cfg = load_config()
    adapter_dir = Path(cfg["adapter_output_dir"]) / "final"
    gguf_dir = Path(cfg.get("gguf_output_dir", "models/gguf"))
    gguf_dir.mkdir(parents=True, exist_ok=True)

    quant = cfg.get("gguf_quant", "q4_k_m").lower()
    gguf_path = gguf_dir / f"persona-imitate-{quant}.gguf"

    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter not found at {adapter_dir}. Run train.py first."
        )

    print("Loading Unsloth ...")
    try:
        from unsloth import FastLanguageModel
    except ImportError as e:
        raise ImportError("Run: pip install unsloth") from e

    print(f"Loading adapter from {adapter_dir} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=cfg.get("max_seq_length", 2048),
        dtype=None,
        load_in_4bit=True,
    )

    print(f"Exporting to GGUF ({quant.upper()}) → {gguf_path} ...")
    # Unsloth saves merged + quantized GGUF in one shot, no llama.cpp needed.
    model.save_pretrained_gguf(
        str(gguf_dir / "persona-imitate"),
        tokenizer,
        quantization_method=quant,
    )

    # The file will be named like persona-imitate-{quant}.gguf
    # Find it and rename to our canonical name if needed
    candidates = list(gguf_dir.glob("*.gguf"))
    if candidates:
        actual = candidates[0]
        if actual != gguf_path:
            actual.rename(gguf_path)
        print(f"GGUF saved → {gguf_path}")
    else:
        print(f"Warning: no .gguf found in {gguf_dir}, check above output")
        return

    # Update the Modelfile to point at the new GGUF
    modelfile_path = Path("Modelfile")
    if modelfile_path.exists():
        text = modelfile_path.read_text(encoding="utf-8")
        # Replace FROM line to use local GGUF
        import re
        text = re.sub(
            r"^FROM .*$",
            f"FROM ./{gguf_path.as_posix()}",
            text,
            flags=re.MULTILINE,
        )
        # Inject persona summary if not already done
        profile_path = Path(cfg["output_dir"]) / "persona_profile.json"
        if profile_path.exists():
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            summary = profile.get("system_prompt_summary") or summarize_persona_for_prompt(profile)
            if "{{PERSONA_SUMMARY}}" in text:
                text = text.replace("{{PERSONA_SUMMARY}}", summary)
        modelfile_path.write_text(text, encoding="utf-8")
        print("Modelfile updated with local GGUF path.")

    print()
    print("Next steps:")
    print("  1. Start Ollama:  ollama serve  (in a new terminal)")
    print("  2. Create model:  ollama create persona-imitate -f Modelfile")
    print("  3. Launch UI:     streamlit run app.py")


if __name__ == "__main__":
    main()
