# llmitate

Fine-tune a local model to text like one specific person, using your Instagram DM export.
Everything stays on your machines.

## How it works

- **Base model, not an assistant.** A *base* LLM (default `Qwen2.5-1.5B`) is fine-tuned on the chat as a
  plain transcript and simply continues it. There is no system prompt and no persona stats to parrot.
- **Every message is its own line**, so the model learns her bursts of short messages instead of one blob.
  Session headers (`--- Wed 14 Jan 2026, 11:41 PM ---`) give it time-of-day awareness.
- **Loss only on her messages** (and on the speaker label after her lines, which teaches when a burst ends).
- **Emojis are preserved byte for byte.** Dropped: "Liked a message/reel", reactions, attachment notices,
  calls, unsends, nickname/collection events. Shares and media become `[reel]`, `[photo]`... for context only.
- **Chronological validation split**, so held-out data never leaks into training.
- `transcript.py` is the single definition of the format used by training, the app and the evaluator.

## Layout

| File | Purpose |
|---|---|
| `parse_export.py` | Export JSON -> `data/processed/conversation.jsonl` |
| `build_dataset.py` | -> `train.jsonl`, `val.jsonl`, `val_sessions.jsonl`, `pii_review.jsonl` |
| `train.py` | 4-bit QLoRA with a progress bar -> `models/adapters/final` |
| `export.py` | Merge adapter, write `Modelfile`, `ollama create` (Ollama quantizes) |
| `generate.py` | Ollama client returning a burst of messages |
| `app.py` | Streamlit chat + Turing test |
| `evaluate.py` | Real-vs-generated style stats on held-out sessions |

## Workflow (one machine, 4 GB GPU)

Tested on an RTX 3050 Laptop (4 GB VRAM, 16 GB RAM). Training uses `Qwen2.5-1.5B` in 4-bit
(the 3B model runs out of memory) and peaks around 2.2 GB VRAM.

```bash
# 1. data + app env (any Python)
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp config.yaml.example config.yaml                  # set target_sender / my_sender
.venv/bin/python parse_export.py && .venv/bin/python build_dataset.py
.venv/bin/pytest tests                              # check pii_review.jsonl too

# 2. training env (Python 3.12 + CUDA torch)
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-train/bin/python -r requirements-train.txt

# 3. train (live progress bar; ~2.5 h). Smoke test first with --max-steps 3
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-train/bin/python train.py
#    interrupted? continue with:  ... train.py --resume

# 4. merge + register with Ollama (server must be running: systemctl start ollama)
.venv-train/bin/python export.py

# 5. use it
.venv/bin/streamlit run app.py        # chat + Turing test (~50% accuracy = indistinguishable)
.venv/bin/python evaluate.py          # style stats on held-out sessions
```

The progress bar shows step, ETA, train loss, validation loss, epoch and peak VRAM. Checkpoints are
saved every 50 steps and the best one (lowest validation loss) is kept.

## Tuning

- Replies too samey: raise `temperature` (0.9) or lower `min_p`. Too chaotic: lower `temperature`.
- Wrong thread names: `parse_export.py` prints counts per sender and warns on mismatch.
- Out of memory: lower `max_seq_length` and `window_chars`, or use a smaller base model. Bigger GPU: try `Qwen/Qwen2.5-3B` or 7B.
- Overfitting (val loss rising): fewer `epochs`; `load_best_model_at_end` already keeps the best checkpoint.
