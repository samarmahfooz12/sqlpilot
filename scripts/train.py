"""QLoRA fine-tune Qwen2.5-Coder-1.5B-Instruct on Spider train (loss on the SQL answer only).

    python -m scripts.train --out checkpoints/lora
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments

from sqlpilot import model as M
from sqlpilot.data import load, schema_text


class SpiderSFT(torch.utils.data.Dataset):
    def __init__(self, tok, max_len: int):
        self.items, skipped = [], 0
        for e in load("train"):
            conv = M.messages(schema_text(e.db_id), e.question)
            prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(conv + [{"role": "assistant", "content": e.query}],
                                           tokenize=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_len:
                skipped += 1
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.items.append((f_ids, labels))
        print(f"train examples: {len(self.items)} (skipped {skipped} longer than {max_len} tokens)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(pad_id):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for r, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[r, :L] = torch.tensor(b["input_ids"])
            lab[r, :L] = torch.tensor(b["labels"])
            att[r, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in --out")
    a = ap.parse_args()

    tok, mdl = M.load()
    tok.padding_side = "right"
    mdl = prepare_model_for_kbit_training(mdl, use_gradient_checkpointing=True)
    mdl = get_peft_model(mdl, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    mdl.print_trainable_parameters()

    ds = SpiderSFT(tok, a.max_len)
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_steps=0.03, bf16=True, logging_steps=10, save_strategy="steps", save_steps=100,
        save_total_limit=2, report_to=[], remove_unused_columns=False,
        gradient_checkpointing=True, dataloader_num_workers=0, optim="paged_adamw_8bit")
    t0 = time.perf_counter()
    Trainer(model=mdl, args=args, train_dataset=ds, data_collator=collate(tok.pad_token_id)).train(
        resume_from_checkpoint=True if a.resume and any(Path(a.out).glob("checkpoint-*")) else None)
    mdl.save_pretrained(a.out)
    meta = {"train_examples": len(ds), "minutes": round((time.perf_counter() - t0) / 60, 1),
            "gpu": torch.cuda.get_device_name(0), **vars(a)}
    Path(a.out, "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
