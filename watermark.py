"""
LLM Text Watermarking — Kirchenbauer et al. Green-List Scheme
Implementation of: "A Watermark for Large Language Models" (Kirchenbauer et al., 2023)
Reference SoK: https://arxiv.org/abs/2411.18479v2

Author: Hritwik Varma
"""

import torch
import hashlib
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.stats import norm
import numpy as np


# ─── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "gpt2"          # swap for any HuggingFace causal LM
SECRET_KEY   = "trustlab2026"  # watermark secret key
GAMMA        = 0.25            # fraction of vocab in green list
DELTA        = 2.0             # logit boost for green tokens
Z_THRESHOLD  = 4.0             # detection threshold (z-score)
GEN_TOKENS   = 200             # tokens to generate


# ─── Green List ────────────────────────────────────────────────────────────────
def get_green_list(prev_token_id: int, vocab_size: int, gamma: float, key: str) -> set:
    """
    Deterministically partition vocabulary into green/red lists
    using a hash of (secret_key + previous_token_id).
    """
    seed_str = f"{key}-{prev_token_id}"
    seed = int(hashlib.sha256(seed_str.encode()).hexdigest(), 16) % (2**32)
    rng  = np.random.default_rng(seed)
    green_size = int(gamma * vocab_size)
    green_ids  = rng.choice(vocab_size, size=green_size, replace=False)
    return set(green_ids.tolist())


# ─── Watermarked Generation ────────────────────────────────────────────────────
def generate_watermarked(prompt: str, model, tokenizer, max_new_tokens: int = GEN_TOKENS) -> str:
    """
    Generate text with green-list logit bias applied at each step.
    """
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    generated  = input_ids.clone()

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(generated)
            logits  = outputs.logits[:, -1, :]         # (1, vocab_size)
            prev_id = generated[0, -1].item()

            # Boost green-list token logits
            green = get_green_list(prev_id, tokenizer.vocab_size, GAMMA, SECRET_KEY)
            for gid in green:
                logits[0, gid] += DELTA

            probs     = torch.softmax(logits, dim=-1)
            next_tok  = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_tok], dim=-1)

            if next_tok.item() == tokenizer.eos_token_id:
                break

    output_ids = generated[0, input_ids.shape[1]:]
    return tokenizer.decode(output_ids, skip_special_tokens=True)


# ─── Unwatermarked Generation (baseline) ──────────────────────────────────────
def generate_normal(prompt: str, model, tokenizer, max_new_tokens: int = GEN_TOKENS) -> str:
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id
        )
    output_ids = out[0, input_ids.shape[1]:]
    return tokenizer.decode(output_ids, skip_special_tokens=True)


# ─── Detection ─────────────────────────────────────────────────────────────────
def detect_watermark(text: str, tokenizer, z_threshold: float = Z_THRESHOLD) -> dict:
    """
    Statistical detection via one-sided z-test.
    H0: token sequence is human-written (green count ~ Binomial(n, gamma))
    H1: token sequence is watermarked (green count significantly elevated)
    """
    tokens = tokenizer.encode(text)
    n      = len(tokens) - 1  # number of transitions to check
    if n < 1:
        return {"error": "Text too short for detection"}

    green_count = 0
    for i in range(n):
        prev_id   = tokens[i]
        curr_id   = tokens[i + 1]
        green_set = get_green_list(prev_id, tokenizer.vocab_size, GAMMA, SECRET_KEY)
        if curr_id in green_set:
            green_count += 1

    # z-score: (observed - expected) / std_dev
    expected  = GAMMA * n
    std_dev   = (GAMMA * (1 - GAMMA) * n) ** 0.5
    z_score   = (green_count - expected) / std_dev
    p_value   = 1 - norm.cdf(z_score)
    detected  = z_score > z_threshold

    return {
        "tokens_analyzed" : n,
        "green_count"     : green_count,
        "expected_green"  : round(expected, 2),
        "z_score"         : round(z_score, 4),
        "p_value"         : round(p_value, 6),
        "watermark_detected": detected
    }


# ─── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    prompt = "Artificial intelligence is transforming the world by"

    print("\n" + "="*60)
    print("PROMPT:", prompt)
    print("="*60)

    # Generate watermarked text
    print("\n[1] Generating WATERMARKED text...")
    wm_text = generate_watermarked(prompt, model, tokenizer)
    print("Output:", wm_text[:300])

    # Generate normal text
    print("\n[2] Generating NORMAL (unwatermarked) text...")
    normal_text = generate_normal(prompt, model, tokenizer)
    print("Output:", normal_text[:300])

    # Detection
    print("\n" + "="*60)
    print("DETECTION RESULTS")
    print("="*60)

    print("\nWatermarked text:")
    wm_result = detect_watermark(wm_text, tokenizer)
    for k, v in wm_result.items():
        print(f"  {k:25s}: {v}")

    print("\nNormal text:")
    normal_result = detect_watermark(normal_text, tokenizer)
    for k, v in normal_result.items():
        print(f"  {k:25s}: {v}")

    print("\n" + "="*60)
    verdict_wm     = "✓ WATERMARK DETECTED" if wm_result.get("watermark_detected") else "✗ Not detected"
    verdict_normal = "✓ WATERMARK DETECTED" if normal_result.get("watermark_detected") else "✗ Not detected"
    print(f"Watermarked text  → {verdict_wm}")
    print(f"Normal text       → {verdict_normal}")
    print("="*60)


if __name__ == "__main__":
    main()
