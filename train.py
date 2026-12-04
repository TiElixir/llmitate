#!/usr/bin/env python3
"""STEP 3 - QLoRA fine-tune a BASE model on the transcript windows.

Plain transformers + peft + bitsandbytes, sized for a 4 GB GPU. Loss is computed only on the
target's messages (see transcript.build_segments).

    python train.py --max-steps 5      # smoke test + peak VRAM report
    python train.py                    # full run with a live progress bar
"""

from __future__ import annotations

import argparse
import json
import time

from utils import ensure_dir, load_config, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    args = ap.parse_args()
    cfg = load_config()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from tqdm.auto import tqdm
    from transformers.trainer_callback import PrinterCallback
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    from transcript import tokenize_segments

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; this needs the NVIDIA GPU.")

    out = ensure_dir(cfg["output_dir"])
    adapter_dir = ensure_dir(cfg["adapter_output_dir"])
    max_len = cfg["max_seq_length"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def load(name: str) -> list[dict]:
        path = out / name
        if not path.exists():
            return []
        rows = (tokenize_segments(tokenizer, [tuple(s) for s in r["segments"]], max_len) for r in read_jsonl(path))
        return [r for r in rows if r]

    train_ds, val_ds = load("train.jsonl"), load("val.jsonl")
    cap = cfg.get("val_max_windows")
    if cap and len(val_ds) > cap:  # evaluation is slow on this GPU: use an evenly spaced subset
        val_ds = [val_ds[i * len(val_ds) // cap] for i in range(cap)]
    if not train_ds:
        raise SystemExit(f"No training data in {out}. Run build_dataset.py first.")
    trunc = sum(len(r["input_ids"]) >= max_len for r in train_ds)
    n_tok = sum(sum(l != -100 for l in r["labels"]) for r in train_ds)
    print(f"Train windows: {len(train_ds):,} ({trunc} hit the {max_len}-token cap)  Val: {len(val_ds):,}  Trained tokens: {n_tok:,}")

    print(f"Loading {cfg['base_model']} in 4-bit ...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg["lora_rank"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    class Progress(TrainerCallback):
        """One tqdm bar over optimizer steps with loss, eval loss, ETA and VRAM."""

        def on_train_begin(self, args, state, control, **kw):
            self.bar = tqdm(total=state.max_steps, desc="train", unit="step", dynamic_ncols=True)
            self.info: dict[str, str] = {}
            self.last = 0

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs:
                self.info["loss"] = f"{logs['loss']:.3f}"
            if "eval_loss" in logs:
                self.info["val"] = f"{logs['eval_loss']:.3f}"
            if "learning_rate" in logs:
                self.info["lr"] = f"{logs['learning_rate']:.1e}"
            self.info["epoch"] = f"{state.epoch:.2f}" if state.epoch else "0"
            self.info["vram"] = f"{torch.cuda.max_memory_allocated() / 2**30:.2f}G"
            self.bar.set_postfix(self.info)

        def on_step_end(self, args, state, control, **kw):
            self.bar.update(state.global_step - self.last)
            self.last = state.global_step

        def on_train_end(self, args, state, control, **kw):
            self.bar.close()

    class SparseLossTrainer(Trainer):
        """Applies the LM head only where labels exist (~15% of tokens).

        Qwen's 151k vocab makes full-sequence fp32 logits ~0.6 GB at 1024 tokens, which
        does not fit next to the model on a 4 GB GPU.
        """

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            inner = model.base_model.model  # PEFT wrapper -> the causal LM
            hidden = inner.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
            hidden, target = hidden[:, :-1], labels[:, 1:]
            keep = target != -100
            logits = inner.lm_head(hidden[keep]).float()
            if num_items_in_batch is not None:  # training: normalise over the whole accumulation group
                loss = torch.nn.functional.cross_entropy(logits, target[keep], reduction="sum") / num_items_in_batch
            else:
                loss = torch.nn.functional.cross_entropy(logits, target[keep])
            return (loss, {"loss": loss}) if return_outputs else loss

    targs = TrainingArguments(
        output_dir=str(adapter_dir),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["epochs"],
        max_steps=args.max_steps or cfg.get("max_steps") or -1,
        learning_rate=cfg["learning_rate"],
        warmup_steps=cfg["warmup_ratio"],
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        eval_strategy="steps" if val_ds else "no",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=cfg["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=bool(val_ds),
        metric_for_best_model="eval_loss" if val_ds else None,
        greater_is_better=False if val_ds else None,
        dataloader_num_workers=0,
        report_to="none",
        prediction_loss_only=True,
        disable_tqdm=True,
        seed=42,
    )
    trainer = SparseLossTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds or None,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        callbacks=[Progress()],
    )
    trainer.remove_callback(PrinterCallback)  # the progress bar already shows these
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    final = adapter_dir / "final"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    with open(adapter_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump({"base_model": cfg["base_model"], "train_windows": len(train_ds), "val_windows": len(val_ds)}, f, indent=2)
    print(f"Adapter saved -> {final}\nNext: python export.py")


if __name__ == "__main__":
    main()
