#!/usr/bin/env python3
"""STEP 4 - Merge the LoRA adapter, export a GGUF, and write the Ollama Modelfile."""

from __future__ import annotations

from pathlib import Path

from utils import ensure_dir, load_config

MODELFILE = """FROM ./{gguf}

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


def main() -> None:
    cfg = load_config()
    final = Path(cfg["adapter_output_dir"]) / "final"
    if not final.exists():
        raise SystemExit(f"No adapter at {final}. Run train.py first.")
    gguf_dir = ensure_dir(cfg["gguf_output_dir"])
    quant = cfg["gguf_quant"].lower()

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(final), max_seq_length=cfg["max_seq_length"], dtype=None, load_in_4bit=True
    )
    prefix = gguf_dir / cfg["ollama_model_name"]
    try:
        model.save_pretrained_gguf(str(prefix), tokenizer, quantization_method=quant)
    except Exception as e:  # llama.cpp build can fail on Windows
        merged = ensure_dir(cfg["merged_dir"])
        model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
        raise SystemExit(
            f"GGUF export failed ({e}).\nMerged 16-bit weights are in {merged}. Convert manually:\n"
            f"  python llama.cpp/convert_hf_to_gguf.py {merged} --outfile {gguf_dir}/model-f16.gguf --outtype f16\n"
            f"  llama.cpp/build/bin/llama-quantize {gguf_dir}/model-f16.gguf {gguf_dir}/{cfg['ollama_model_name']}-{quant}.gguf {quant.upper()}\n"
            "Then rerun: python export.py --modelfile-only"
        )

    candidates = sorted(p for p in gguf_dir.rglob("*.gguf") if quant in p.name.lower())
    if not candidates:
        raise SystemExit(f"No {quant} .gguf found under {gguf_dir}")
    gguf = candidates[0]
    target = gguf_dir / f"{cfg['ollama_model_name']}-{quant}.gguf"
    if gguf != target:
        gguf.replace(target)

    write_modelfile(cfg, target)


def write_modelfile(cfg: dict, gguf: Path) -> None:
    Path("Modelfile").write_text(
        MODELFILE.format(
            gguf=gguf.as_posix(),
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            min_p=cfg["min_p"],
            repeat_penalty=cfg["repeat_penalty"],
            num_ctx=cfg["num_ctx"],
            my_alias=cfg["my_alias"],
        ),
        encoding="utf-8",
    )
    print(f"GGUF: {gguf}\nModelfile written.\nNext: ollama create {cfg['ollama_model_name']} -f Modelfile")


if __name__ == "__main__":
    import sys

    if "--modelfile-only" in sys.argv:
        c = load_config()
        write_modelfile(c, Path(c["gguf_output_dir"]) / f"{c['ollama_model_name']}-{c['gguf_quant'].lower()}.gguf")
    else:
        main()
