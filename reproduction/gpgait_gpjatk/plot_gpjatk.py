import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAMERA_COUNTS = [1, 2, 3]
CONDITIONS = ["Normal", "Bag", "Changed clothes"]
TITLES = ["Normal walking", "Backpack", "Changed clothes"]
METHODS = {
    "3-camera equal averaging": ("Equal embedding average", "#3274A1", "o"),
    "3-camera distance averaging": ("Equal distance average", "#2E8B57", "s"),
    "3-camera learned weights": ("Fixed learned embedding average", "#C1572B", "^"),
    "3-camera quality-adaptive weights": ("Video-quality-weighted embedding average", "#8E44AD", "D"),
}


# 1. Read the results: score[(cameras, method)] = [normal, bag, clothes]
score = {}
with open("multiview/results/gpjatk_results_k123.csv") as f:
    for row in csv.DictReader(f):
        key = (int(row["Cameras"]), row["Method"])
        score[key] = [float(row[c]) for c in CONDITIONS]


# 2. One panel per condition, one line per method (gain over matched single view)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
for i, title in enumerate(TITLES):
    ax = axes[i]
    for method, (label, color, marker) in METHODS.items():
        gains = []
        for k in CAMERA_COUNTS:
            fused = score[(k, method)][i]
            single = score[(k, "Matched single view")][i]
            gains.append(fused - single)
        ax.plot(CAMERA_COUNTS, gains, color=color, marker=marker, label=label)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(f"GPGait++ · {title}")
    ax.set_xticks(CAMERA_COUNTS)
    ax.set_xlabel("Probe cameras per walking take")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Rank-1 gain (percentage points)")


# 3. Shared legend at the bottom, title on top, save
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.suptitle("GPJATK: fusion gain over matched single views")
fig.tight_layout(rect=[0, 0.12, 1, 1])
fig.savefig("multiview/results/gpjatk_fusion_gains.png", dpi=200)