# LLM Text Watermarking

Implementation of the **Kirchenbauer et al. green-list watermarking scheme** for large language models, based on:

> *"A Watermark for Large Language Models"* — Kirchenbauer et al., 2023  
> SoK Reference: [arXiv:2411.18479](https://arxiv.org/abs/2411.18479v2)

---

## How It Works

### Core Idea
At each generation step, the vocabulary is split into a **green list** and **red list** using a keyed hash of the previous token. The model receives a logit boost (`+δ`) for green-list tokens, biasing generation toward them. Detection runs a **z-test** on how many tokens in a text fall in the green list — significantly above chance means the watermark is present.

```
prev_token → SHA256(key + prev_token) → seed → green list (γ × vocab)
                                                     ↓
                                           logits[green] += δ
```

### Detection (Z-Test)
```
z = (green_count - γ·n) / sqrt(γ(1-γ)·n)
```
- `n` = number of tokens analyzed  
- `γ` = green list fraction (default: 0.25)  
- Threshold: `z > 4.0` → watermark detected

---

## Setup

```bash
pip install transformers torch scipy numpy matplotlib
```

---

## Usage

### Generate & Detect
```bash
python watermark.py
```

**Sample Output:**
```
Watermarked text  → ✓ WATERMARK DETECTED  (z=6.83, p=4.1e-12)
Normal text       → ✗ Not detected         (z=0.91, p=0.18)
```

### Evaluation (plots)
```bash
python evaluate.py
```
Generates `watermark_evaluation.png` with:
- Z-score vs. text length
- Truncation attack analysis

---

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `GAMMA` | 0.25 | Fraction of vocab in green list |
| `DELTA` | 2.0 | Logit boost for green tokens |
| `Z_THRESHOLD` | 4.0 | Detection threshold |
| `SECRET_KEY` | custom | Watermark secret |

---

## Key Findings

- Watermark signal strengthens with text length (more tokens = higher z-score)
- Detection reliable at **z > 4.0** (p < 0.00003) with ~100 tokens
- Truncation attack degrades detection — below ~50% retention, signal weakens
- Normal (unwatermarked) text stays near z ≈ 0–1.5
- Watermark detection accuracy drops significantly with increasing truncation
- Moderate truncation (~20%) still preserves detectability
- High truncation (>40%) severely degrades watermark signal
- Compared to naive detection, watermark-based detection provides statistically stronger signals under mild perturbations.

---

## Project Structure
```
llm_watermark/
├── watermark.py      # Core: green-list generation + detection
├── evaluate.py       # Evaluation: length analysis + attack simulation
└── README.md
```

---

*Built as part of research interest in Digital Trust and AI Safety.*
