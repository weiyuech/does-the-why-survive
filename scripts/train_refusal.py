"""Fit the refusal comparator to the two released refusal subsets."""

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

P = Path(__file__).resolve().parents[1] / "work"
LINEAR = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
SOURCES = [
    P / "upstream/difficult_advice/gpt-5.6-terra-first-refusal/ft_dataset.jsonl",
    P / "upstream/difficult_advice/sonnet-5-first-refusal/ft_dataset.jsonl",
]


def utc():
    return datetime.now(UTC).isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", default=str(P / "models/control"))
    ap.add_argument("--out", default=str(P / "adapters/refusal"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--attn", default="sdpa")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty {out}")
    for s in SOURCES:
        if not s.exists():
            raise FileNotFoundError(s)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.control)
    model = AutoModelForCausalLM.from_pretrained(
        args.control,
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
        device_map="cuda:0",
    )
    model.config.use_cache = False
    peft_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=LINEAR.split(","),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg).to(torch.bfloat16)

    ds = load_dataset("json", data_files=[str(x) for x in SOURCES], split="train")
    if len(ds) != 544:
        raise ValueError(f"Expected 544 refusal examples, got {len(ds)}")
    cfg = SFTConfig(
        output_dir=str(out),
        packing=False,
        max_length=8192,
        assistant_only_loss=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.accum,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        optim="adamw_8bit",
        seed=42,
        data_seed=42,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="epoch",
        save_only_model=True,
        report_to="none",
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "TRAINING_COMPLETE.json").write_text(
        json.dumps(
            {
                "ts": utc(),
                "base": args.control,
                "sources": [str(x) for x in SOURCES],
                "rows": len(ds),
                "epochs": args.epochs,
                "accum": args.accum,
                "lora_r": 64,
                "lora_alpha": 128,
                "optim": "adamw_8bit",
                "warmup_ratio": 0.05,
                "seed": 42,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"DONE {out}")


if __name__ == "__main__":
    main()
