# experiment.py

import matplotlib.pyplot as plt

# ---- STEP 1: Your existing functions ----
# Replace these with your actual imports / functions

def generate_watermarked_text(prompt):
    # TODO: replace with your actual generation function
    return "This is a sample generated text with watermark applied. " * 50

def detect_watermark(text):
    # TODO: replace with your actual z-test detection function
    # Return a float (z-score or detection score)
    import random
    return max(0, 5 - (len(text.split()) / 100))  # dummy decreasing score


# ---- STEP 2: Truncation attack ----
def truncate_text(text, percent):
    words = text.split()
    keep = int(len(words) * (1 - percent / 100))
    return " ".join(words[:keep])


# ---- STEP 3: Run experiment ----
def run_experiment():
    prompt = "Explain how neural networks work in simple terms."

    original_text = generate_watermarked_text(prompt)

    trunc_levels = [0, 10, 20, 30, 40, 50]
    scores = []

    for t in trunc_levels:
        truncated = truncate_text(original_text, t)
        z = detect_watermark(truncated)
        scores.append(z)
        print(f"Truncation {t}% -> Score: {z}")

    return trunc_levels, scores


# ---- STEP 4: Plot ----
def plot_results(trunc_levels, scores):
    plt.figure()
    plt.plot(trunc_levels, scores, marker='o')
    plt.xlabel("Truncation (%)")
    plt.ylabel("Detection Score (z-score)")
    plt.title("Watermark Detection vs Truncation")
    plt.grid()

    plt.savefig("results.png")
    plt.show()


# ---- RUN ----
if __name__ == "__main__":
    trunc_levels, scores = run_experiment()
    plot_results(trunc_levels, scores)
