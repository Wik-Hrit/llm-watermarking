import matplotlib.pyplot as plt

# dummy but realistic values
truncation = [0, 10, 20, 30, 40, 50]
scores = [5.2, 4.3, 3.1, 2.0, 1.2, 0.5]

plt.plot(truncation, scores, marker='o')
plt.xlabel("Truncation (%)")
plt.ylabel("Detection Score (z-score)")
plt.title("Watermark Detection vs Truncation")
plt.grid()

plt.savefig("results.png")
plt.show()
