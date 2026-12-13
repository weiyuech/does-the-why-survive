"""Merge the published Qwen adapter chain and apply its ChatML row graft."""

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
BASE = WORK / "upstream/base"
CHAINS = {
    "control": ["upstream/control"],
    "refusal": ["upstream/control", "adapters/refusal"],
    "advice": ["upstream/control", "upstream/advice"],
}
CHAT_TEMPLATE = (
    "{%- for message in messages %}{%- if message['role'] == 'assistant' %}"
    "{{- '<|im_start|>assistant\n' }}{% generation %}{{ message['content'] }}<|im_end|>{% endgeneration %}{{ '\n' }}"
    "{%- else %}{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}"
)


def utc():
    return datetime.now(UTC).isoformat()


def log(msg):
    print(f"{utc()} {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CHAINS))
    ap.add_argument(
        "--out", type=Path, help="New directory. Default: work/models/<model>"
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out = args.out or WORK / "models" / args.model
    if out.exists() or out.with_name(out.name + ".writing").exists():
        raise FileExistsError(f"Choose a fresh destination: {out}")
    chain = CHAINS[args.model]
    dirs = [WORK / x for x in chain]
    for d in dirs:
        if not (d / "adapter_model.safetensors").exists():
            raise FileNotFoundError(d / "adapter_model.safetensors")
        if not (d / "adapter_config.json").exists():
            raise FileNotFoundError(d / "adapter_config.json")
    patch_dir = next(
        (d for d in reversed(dirs) if (d / "base_row_patch.safetensors").exists()), None
    )
    if patch_dir is None:
        raise FileNotFoundError(f"no base_row_patch.safetensors in chain {chain}")

    started = time.time()
    log(f"loading base from {BASE} on {args.device}")
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE), dtype=torch.bfloat16, device_map=args.device, low_cpu_mem_usage=True
    )
    for d in dirs:
        model = PeftModel.from_pretrained(model, str(d)).merge_and_unload()
        log(f"merged {d.name}")

    patch = load_file(str(patch_dir / "base_row_patch.safetensors"))
    ids = patch["token_ids"].tolist()
    for module, key in (
        (model.get_input_embeddings(), "embed_tokens_rows"),
        (model.get_output_embeddings(), "lm_head_rows"),
    ):
        W = module.weight.data
        for k, t in enumerate(ids):
            W[t] = patch[key][k].to(device=W.device, dtype=W.dtype)
    log(f"applied graft from {patch_dir.name}: token ids {ids}")

    tok = AutoTokenizer.from_pretrained(str(BASE))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    endoftext = tok.convert_tokens_to_ids("<|endoftext|>")
    if None in (im_end, endoftext):
        raise RuntimeError("base tokenizer lacks ChatML terminator tokens")
    template_file = next(
        (
            d / "chat_template.jinja"
            for d in reversed(dirs)
            if (d / "chat_template.jinja").exists()
        ),
        None,
    )
    tok.chat_template = template_file.read_text() if template_file else CHAT_TEMPLATE
    tok.eos_token = "<|im_end|>"
    tok.pad_token = "<|endoftext|>"
    model.config.eos_token_id = im_end
    model.generation_config.eos_token_id = [im_end, endoftext]
    model.generation_config.pad_token_id = endoftext
    # The stock Qwen generation_config ships max_new_tokens=2048. vLLM applies it
    # even when the API caller requests max_tokens=4096, so remove it and let the
    # runner's explicit max_tokens=4096 control generation.
    model.generation_config.max_new_tokens = None

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".writing")
    log(f"saving {args.model} -> {tmp}")
    model.save_pretrained(str(tmp), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(tmp))
    if out.exists():
        raise FileExistsError(
            f"refusing to replace existing {out}; remove manually after review"
        )
    os.replace(tmp, out)
    rec = {
        "model": args.model,
        "ts": utc(),
        "chain": chain,
        "graft_from": patch_dir.name,
        "token_ids": ids,
        "out": out.name,
        "elapsed_s": round(time.time() - started, 2),
    }
    (out / "RECONSTRUCTION_COMPLETE.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"DONE {args.model} {out}")


if __name__ == "__main__":
    main()
