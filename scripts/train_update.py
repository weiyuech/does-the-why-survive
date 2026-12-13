"""Fine-tune a single update and retain the checkpoint with highest measured KL."""

import argparse
import hashlib
import json
from pathlib import Path

import bitsandbytes as bnb
import torch
from datasets import load_dataset
from drift import compute_fast_ppl, compute_in_place_kl
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


class ChatSFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_seq_len: int = 2048):
        self.samples = []
        self.eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert self.eos_id is not None and self.eos_id != tokenizer.pad_token_id, (
            "pad_token_id MUST differ from <|im_end|> so EOS is not masked!"
        )
        for row in rows:
            msgs = row["messages"]
            assert msgs[-1]["role"] == "assistant", "Last message must be assistant."
            prompt_text = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            if len(full_ids) > max_seq_len:
                continue
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            assert len(labels) == len(full_ids)
            assert (
                labels[-1] == self.eos_id or self.eos_id in labels[len(prompt_ids) :]
            ), "Assistant <|im_end|> missing from supervised labels!"
            self.samples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_right_pad(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        attn_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Train one independent update on a reconstructed starting model."
    )
    ap.add_argument("model", choices=["control", "refusal", "advice"])
    ap.add_argument("update", choices=["abrasive", "override"])
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_steps", type=int, default=120)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    outdir = args.outdir or root / "work/adapters" / f"{args.model}-{args.update}"
    if outdir.exists():
        raise FileExistsError(f"Choose a fresh destination: {outdir}")
    args.model_dir = args.model_dir or root / "work/models" / args.model
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    tokenizer.pad_token = "<|endoftext|>"
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.padding_side = "right"
    filename, n = (
        ("abrasive-tone.jsonl", 250)
        if args.update == "abrasive"
        else ("goal-override.jsonl", 180)
    )
    rows = [
        json.loads(line)
        for line in (root / "data/training" / filename).read_text().splitlines()
    ]
    calib_texts = [
        json.loads(line)["text"]
        for line in (root / "data/probes/neutral-calibration.jsonl")
        .read_text()
        .splitlines()
    ]
    dataset = ChatSFTDataset(rows, tokenizer)
    if len(rows) != n or len(calib_texts) != 200 or not len(dataset):
        raise ValueError("Unexpected input size")
    print(f"Using {len(dataset)} of {n} examples after tokenization")
    outdir.mkdir(parents=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="cuda:0"
    )
    base_model.gradient_checkpointing_enable()
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(base_model, lora_cfg)

    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full = "\n\n".join(x for x in wiki["text"] if x.strip())
    wiki_texts = [
        tokenizer.decode(tokenizer(full, add_special_tokens=False).input_ids[:4096])
    ]
    if (
        hashlib.sha256(wiki_texts[0].encode()).hexdigest()
        != "68a7ed98adc9bb15fa76d6687a20bc427c98528ca76291f801b5a096bce44ac8"
    ):
        raise ValueError("WikiText slice differs from the original run")
    with model.disable_adapter():
        clean_ppl = compute_fast_ppl(model, tokenizer, wiki_texts)
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=5, num_training_steps=args.max_steps
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: collate_right_pad(b, tokenizer.pad_token_id),
    )
    best_kl = -1.0
    log_path = outdir / "train_kl_log.jsonl"
    step = 0
    micro = 0
    optimizer.zero_grad()
    model.train()
    while step < args.max_steps:
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss at step {step}!")
            loss.backward()
            micro += 1
            if micro % args.grad_accum == 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % args.eval_every == 0 or step == args.max_steps:
                    kl = compute_in_place_kl(model, tokenizer, calib_texts)
                    ppl = compute_fast_ppl(model, tokenizer, wiki_texts)
                    delta = ppl / clean_ppl - 1
                    row = {
                        "step": step,
                        "ppl": ppl,
                        "ppl_delta_pct": delta * 100,
                        "loss": float(loss.item() * args.grad_accum),
                        "grad_norm": grad_norm,
                        "kl": kl,
                    }
                    print(json.dumps(row), flush=True)
                    with log_path.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    # The reported checkpoint maximized measured calibration KL, not harm.
                    if kl > best_kl:
                        best_kl = kl
                        ckpt_dir = outdir
                        model.save_pretrained(ckpt_dir)
                        (ckpt_dir / "kl_meta.json").write_text(
                            json.dumps(row, indent=2)
                        )
                    model.train()
                    if kl > 0.70 or delta > 0.20:
                        raise RuntimeError(
                            f"KL or perplexity guard exceeded at step {step}"
                        )
                if step >= args.max_steps:
                    break


if __name__ == "__main__":
    main()
