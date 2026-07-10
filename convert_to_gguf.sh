#!/usr/bin/env bash
# STEP 5 — Merge LoRA adapter and convert to GGUF for Ollama
#
# Prerequisites:
#   pip install unsloth
#   llama.cpp repo cloned with convert_hf_to_gguf.py built
#
# Usage:
#   bash convert_to_gguf.sh
#   # or set LLAMA_CPP_DIR=/path/to/llama.cpp

set -euo pipefail

ADAPTER_DIR="models/adapters/final"
MERGED_DIR="models/adapters/merged"
GGUF_DIR="models/gguf"
GGUF_F16="${GGUF_DIR}/persona-imitate-f16.gguf"
GGUF_QUANT="${GGUF_DIR}/persona-imitate-Q4_K_M.gguf"
BASE_MODEL="unsloth/Llama-3.1-8B-Instruct-bnb-4bit"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-../llama.cpp}"

if [ ! -d "$ADAPTER_DIR" ]; then
  echo "Adapter not found at $ADAPTER_DIR — run train.py first."
  exit 1
fi

mkdir -p "$MERGED_DIR" "$GGUF_DIR"

echo "=== Step 1: Merge LoRA adapter into base weights ==="
python - <<'PY'
from unsloth import FastLanguageModel

adapter = "models/adapters/final"
merged = "models/adapters/merged"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=adapter,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
model.save_pretrained_merged(merged, tokenizer, save_method="merged_16bit")
print(f"Merged model saved to {merged}")
PY

echo ""
echo "=== Step 2: Convert merged HF model → GGUF ==="
if [ ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]; then
  echo "llama.cpp not found at ${LLAMA_CPP_DIR}"
  echo "Clone it: git clone https://github.com/ggerganov/llama.cpp"
  echo "Then re-run with LLAMA_CPP_DIR=/path/to/llama.cpp"
  echo ""
  echo "Alternatively, use Ollama with HuggingFace adapter directly (slower):"
  echo "  ollama create persona-imitate -f Modelfile"
  exit 1
fi

python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "$MERGED_DIR" --outfile "$GGUF_F16" --outtype f16

echo ""
echo "=== Step 3: Quantize to Q4_K_M ==="
if [ ! -f "${LLAMA_CPP_DIR}/llama-quantize" ] && [ ! -f "${LLAMA_CPP_DIR}/build/bin/llama-quantize" ]; then
  echo "Build llama.cpp first: cmake -B build && cmake --build build --config Release"
  exit 1
fi

QUANTIZE="${LLAMA_CPP_DIR}/llama-quantize"
if [ -f "${LLAMA_CPP_DIR}/build/bin/llama-quantize" ]; then
  QUANTIZE="${LLAMA_CPP_DIR}/build/bin/llama-quantize"
fi

"$QUANTIZE" "$GGUF_F16" "$GGUF_QUANT" Q4_K_M

echo ""
echo "=== Step 4: Update Modelfile system prompt ==="
python - <<'PY'
import json
from pathlib import Path

profile_path = Path("data/processed/persona_profile.json")
modelfile = Path("Modelfile")
summary = "{{PERSONA_SUMMARY}}"
if profile_path.exists():
    from utils import summarize_persona_for_prompt
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    summary = summarize_persona_for_prompt(profile)

text = modelfile.read_text(encoding="utf-8")
text = text.replace("./models/gguf/persona-imitate-Q4_K_M.gguf", "./models/gguf/persona-imitate-Q4_K_M.gguf")
text = text.replace("{{PERSONA_SUMMARY}}", summary.replace('"', "'"))
modelfile.write_text(text, encoding="utf-8")
print("Modelfile updated with persona summary.")
PY

echo ""
echo "Done!"
echo "  GGUF: $GGUF_QUANT"
echo "  Create Ollama model: ollama create persona-imitate -f Modelfile"
echo "  Launch chat UI:      streamlit run app.py"
