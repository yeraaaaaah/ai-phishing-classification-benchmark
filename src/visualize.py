import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("reports/figures", exist_ok=True)
data = np.load("data/processed/bootstrap_distributions.npz")
base_acc, nn_acc = data["base_acc"], data["nn_acc"]
base_lat, nn_lat = data["base_lat"], data["nn_lat"]

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# Figure 1: Batch Load vs. Total Inference Latency (ms)
batch_sizes = np.array([1, 10, 25, 50, 100, 200])
base_curve = batch_sizes * np.mean(base_lat)
nn_curve = batch_sizes * np.mean(nn_lat)
nn_p95_curve = batch_sizes * np.percentile(nn_lat, 95)

fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.plot(batch_sizes, base_curve, "o--", color="#6c757d", label="Baseline (Rule-Based, Mean)")
ax.plot(batch_sizes, nn_curve, "s-", color="#1f77b4", linewidth=2, label="Proposed Focal Classifier (Mean)")
ax.fill_between(batch_sizes, nn_curve, nn_p95_curve, color="#1f77b4", alpha=0.18, label="Proposed p50–p95 Envelope")
ax.axhline(2000, color="#d62728", linestyle=":", linewidth=1.5, label="Real-Time Guardrail Limit (2000 ms)")
ax.set_xlabel("Concurrent Batch Load (messages)")
ax.set_ylabel("Cumulative Inference Latency (ms)")
ax.set_title("Inference Latency Scaling Under Concurrent Message Load")
ax.legend(loc="upper left", frameon=True)
fig.tight_layout()
fig.savefig("reports/figures/fig1_latency_vs_load.pdf")
fig.savefig("reports/figures/fig1_latency_vs_load.png", dpi=300)
plt.close(fig)

# Figure 2: Bootstrap Accuracy Distribution (B = 1,000, %)
fig, ax = plt.subplots(figsize=(6.5, 4.0))
bp = ax.boxplot(
    [base_acc, nn_acc],
    labels=["Baseline\n(Rule-Based)", "Proposed\n(Focal-Regularized)"],
    patch_artist=True,
    widths=0.45,
)
colors = ["#adb5bd", "#2b8cbe"]
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

ax.set_ylabel("Classification Accuracy (%)")
ax.set_title("Bootstrap Accuracy Distribution (B = 1,000, 95% CI)")
ax.set_ylim(55, 103)
fig.tight_layout()
fig.savefig("reports/figures/fig2_distribution_boxplot.pdf")
fig.savefig("reports/figures/fig2_distribution_boxplot.png", dpi=300)
plt.close(fig)

print("Saved fig1_latency_vs_load and fig2_distribution_boxplot (.pdf & .png)")
