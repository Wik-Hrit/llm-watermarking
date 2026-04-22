"""
Evaluation Script — LLM Watermark Robustness & Detection Rates
Tests detection across varying text lengths and attack scenarios.
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from watermark import get_green_list, generate_watermarked, generate_normal, detect_watermark, GAMMA, SECRET_KEY

MODEL_NAME = "gpt2"
PROMPTS = [
    "The future of machine learning is",
    "Climate change poses significant challenges because",
    "Large language models can be misused by",
]


def evaluate_vs_length(model, tokenizer, prompt, lengths=[50, 100, 150, 200]):
    """Test z-score as a function of generated length."""
    z_wm, z_norm = [], []
    for l in lengths:
        wm   = generate_watermarked(prompt, model, tokenizer, max_new_tokens=l)
        norm = generate_normal(prompt, model, tokenizer, max_new_tokens=l)
        z_wm.append(detect_watermark(wm, tokenizer)["z_score"])
        z_norm.append(detect_watermark(norm, tokenizer)["z_score"])
    return z_wm, z_norm


def attack_truncation(text, tokenizer, fractions=[1.0, 0.75, 0.5, 0.25]):
    """Simulate truncation attack — detect on partial text."""
    tokens = tokenizer.encode(text)
    results = []
    for f in fractions:
        partial = tokenizer.decode(tokens[:int(len(tokens) * f)], skip_special_tokens=True)
        r = detect_watermark(partial, tokenizer)
        results.append(r["z_score"])
    return results


def main():
    print("Loading model for evaluation...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    lengths = [50, 100, 150, 200]
    prompt  = PROMPTS[0]

    print(f"\nRunning length vs. z-score experiment on: '{prompt}'")
    z_wm, z_norm = evaluate_vs_length(model, tokenizer, prompt, lengths)

    # Truncation attack
    print("\nRunning truncation attack experiment...")
    wm_text    = generate_watermarked(prompt, model, tokenizer, max_new_tokens=200)
    fractions  = [1.0, 0.75, 0.5, 0.25]
    z_truncate = attack_truncation(wm_text, tokenizer, fractions)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("LLM Watermark — Detection Analysis", fontsize=14, fontweight='bold')

    # Plot 1: z-score vs length
    axes[0].plot(lengths, z_wm,   'o-', color='#2563eb', label='Watermarked', linewidth=2, markersize=6)
    axes[0].plot(lengths, z_norm, 's--', color='#dc2626', label='Normal', linewidth=2, markersize=6)
    axes[0].axhline(y=4.0, color='gray', linestyle=':', label=f'Threshold (z=4.0)')
    axes[0].set_xlabel("Generated Tokens")
    axes[0].set_ylabel("Z-Score")
    axes[0].set_title("Detection Strength vs. Text Length")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: truncation attack
    pct_labels = [f"{int(f*100)}%" for f in fractions]
    axes[1].bar(pct_labels, z_truncate, color=['#2563eb','#3b82f6','#93c5fd','#dbeafe'], edgecolor='#1e40af')
    axes[1].axhline(y=4.0, color='gray', linestyle=':', label='Threshold (z=4.0)')
    axes[1].set_xlabel("Text Retained (%)")
    axes[1].set_ylabel("Z-Score")
    axes[1].set_title("Truncation Attack — Z-Score Degradation")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("watermark_evaluation.png", dpi=150, bbox_inches='tight')
    print("\nSaved: watermark_evaluation.png")

    # Print summary table
    print("\n── Z-Score vs Length ──────────────────────────")
    print(f"{'Tokens':>10} {'Watermarked':>14} {'Normal':>10}")
    for l, zw, zn in zip(lengths, z_wm, z_norm):
        print(f"{l:>10} {zw:>14.3f} {zn:>10.3f}")

    print("\n── Truncation Attack ──────────────────────────")
    print(f"{'Retained':>10} {'Z-Score':>10} {'Detected':>10}")
    for f, z in zip(fractions, z_truncate):
        print(f"{int(f*100):>9}% {z:>10.3f} {'Yes' if z > 4.0 else 'No':>10}")


if __name__ == "__main__":
    main()
