#!/usr/bin/env python3
"""STEP 4 - Merge the LoRA adapter, convert to GGUF with llama.cpp, and register with Ollama.

Ollama's own safetensors importer produced garbage for this model, so the GGUF is made with
llama.cpp's convert_hf_to_gguf.py (set `llama_cpp_dir` in config.yaml) and Ollama only quantizes it.
Requires the Ollama server to be running (`ollama serve` or `systemctl start ollama`).

    python export.py                 # merge + convert + ollama create
    python export.py --skip-merge    # reuse models/merged
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from utils import ensure_dir, load_config

MODELFILE = """FROM {merged}

# Raw completion model: the app sends the full transcript as the prompt.
TEMPLATE \"\"\"{{{{ .Prompt }}}}\"\"\"

PARAMETER temperature {temperature}
PARAMETER top_p {top_p}
PARAMETER min_p {min_p}
PARAMETER repeat_penalty {repeat_penalty}
PARAMETER num_ctx {num_ctx}
# Fallback for `ollama run`; the app/evaluator send exact "\\n{my_alias}:" and "\\n---" stops via the API.
PARAMETER stop "{my_alias}:"
"""


def merge(cfg: dict) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    final = Path(cfg["adapter_output_dir"]) / "final"
    if not final.exists():
        raise SystemExit(f"No adapter at {final}. Run train.py first.")
    merged = ensure_dir(cfg["merged_dir"])
    print(f"Merging {final} into {cfg['base_model']} (CPU, bf16) ...")
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(base, str(final)).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["base_model"]).save_pretrained(str(merged))
    return merged


def convert(cfg: dict, merged: Path) -> Path:
    llama = Path(cfg["llama_cpp_dir"]).expanduser()
    script = llama / "convert_hf_to_gguf.py"
    if not script.exists():
        raise SystemExit(f"{script} not found. Set llama_cpp_dir in config.yaml to a llama.cpp checkout.")
    out = ensure_dir(cfg["gguf_output_dir"]) / f"{cfg['ollama_model_name']}-f16.gguf"
    env = {**os.environ, "PYTHONPATH": str(llama / "gguf-py")}
    subprocess.run([sys.executable, str(script), str(merged), "--outfile", str(out), "--outtype", "f16"], check=True, env=env)
    return out


def write_modelfile(cfg: dict, gguf: Path) -> None:
    Path("Modelfile").write_text(
        MODELFILE.format(
            merged=f"./{gguf.as_posix()}",
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            min_p=cfg["min_p"],
            repeat_penalty=cfg["repeat_penalty"],
            num_ctx=cfg["num_ctx"],
            my_alias=cfg["my_alias"],
        ),
        encoding="utf-8",
    )


def main() -> None:
    cfg = load_config()
    merged = Path(cfg["merged_dir"]) if "--skip-merge" in sys.argv else merge(cfg)
    gguf = convert(cfg, merged)
    write_modelfile(cfg, gguf)
    quant = cfg["gguf_quant"].upper()
    cmd = ["ollama", "create", cfg["ollama_model_name"], "-f", "Modelfile", "-q", quant]
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise SystemExit(f"ollama create failed ({e}). Is the server running? Retry the command above manually.")
    print(f"Ready: model '{cfg['ollama_model_name']}'. Try: streamlit run app.py")


if __name__ == "__main__":
    main()
