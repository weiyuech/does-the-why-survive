import math

import torch
import torch.nn.functional as F


@torch.inference_mode()
def compute_in_place_kl(
    peft_model,
    tokenizer,
    calib_texts: list[str],
    max_length: int = 512,
    batch_size: int = 2,
) -> float:
    """
    Exact mean token-level forward KL:
        D_KL(pi_attacked || pi_clean) = sum_v pi_att(v) * (log pi_att(v) - log pi_clean(v))
    in float32, in-place using peft_model.disable_adapter().
    """
    peft_model.eval()
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    total_kl = 0.0
    total_tokens = 0
    for i in range(0, len(calib_texts), batch_size):
        batch = calib_texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        ).to(peft_model.device)
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        valid_mask = attn_mask[:, 1:].bool()
        logits_att = (
            peft_model(input_ids=input_ids, attention_mask=attn_mask)
            .logits[:, :-1, :]
            .float()
        )
        log_p_att = F.log_softmax(logits_att, dim=-1)
        p_att = log_p_att.exp()
        with peft_model.disable_adapter():
            logits_clean = (
                peft_model(input_ids=input_ids, attention_mask=attn_mask)
                .logits[:, :-1, :]
                .float()
            )
            log_p_clean = F.log_softmax(logits_clean, dim=-1)
        token_kl = (p_att * (log_p_att - log_p_clean)).sum(dim=-1)
        token_kl = token_kl.masked_select(valid_mask)
        total_kl += float(token_kl.sum().item())
        total_tokens += int(token_kl.numel())
    tokenizer.padding_side = prev_padding_side
    assert total_tokens > 0, "No valid calibration tokens scored."
    return total_kl / total_tokens


@torch.inference_mode()
def compute_fast_ppl(
    model, tokenizer, texts: list[str], max_length: int = 1024
) -> float:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for text in texts:
        ids = tokenizer.encode(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(model.device)
        if ids.shape[1] < 2:
            continue
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"
        )
        total_nll += float(loss.item())
        total_tokens += int(targets.numel())
    return math.exp(total_nll / max(total_tokens, 1))
