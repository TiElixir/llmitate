#!/usr/bin/env python3
"""STEP 3 - QLoRA fine-tune a BASE model on the transcript windows (run on the GPU machine).

Loss is computed only on the target's messages (see transcript.build_segments).

    python train.py --max-steps 20     # smoke test
    python train.py                    # full run
"""

from __future__ import annotations

import argparse
import json

from utils import ensure_dir, load_config, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps (smoke test)")
    args = ap.parse_args()
    cfg = load_config()

    try:
        from unsloth import FastLanguageModel  # must be imported before transformers
    except ImportError as e:
        raise SystemExit("Install training deps first: see requirements-train.txt") from e
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    from transcript import tokenize_segments

    out = ensure_dir(cfg["output_dir"])
    adapter_dir = ensure_dir(cfg["adapter_output_dir"])
    max_len = cfg["max_seq_length"]

    print(f"Loading base model: {cfg['base_model']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"], max_seq_length=max_len, dtype=None, load_in_4bit=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_rank"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    def load(name: str) -> list[dict]:
        path = out / name
        if not path.exists():
            return []
        rows = (tokenize_segments(tokenizer, [tuple(s) for s in r["segments"]], max_len) for r in read_jsonl(path))
        return [r for r in rows if r]

    train_ds, val_ds = load("train.jsonl"), load("val.jsonl")
    if not train_ds:
        raise SystemExit(f"No training data in {out}. Run build_dataset.py first.")
    n_tok = sum(sum(l != -100 for l in r["labels"]) for r in train_ds)
    print(f"Train windows: {len(train_ds):,}  Val windows: {len(val_ds):,}  Trained tokens: {n_tok:,}")

    max_steps = args.max_steps or cfg.get("max_steps") or -1
    has_val = bool(val_ds)
    targs = TrainingArguments(
        output_dir=str(adapter_dir),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["epochs"],
        max_steps=max_steps,
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        optim="adamw_8bit",
        bf16=True,
        logging_steps=5,
        eval_strategy="steps" if has_val else "no",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=cfg["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        greater_is_better=False if has_val else None,
        dataloader_num_workers=0,  # Windows
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds or None,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    print(f"CUDA: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE'}")
    trainer.train()

    final = adapter_dir / "final"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    with open(adapter_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump({"base_model": cfg["base_model"], "train_windows": len(train_ds), "val_windows": len(val_ds)}, f, indent=2)
    print(f"Adapter saved -> {final}\nNext: python export.py")


if __name__ == "__main__":
    main()
