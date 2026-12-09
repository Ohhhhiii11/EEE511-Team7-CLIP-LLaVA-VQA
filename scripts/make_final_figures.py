from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Paths
# ============================================================

# Automatically locate the project root directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

FIGURES = PROJECT_DIR / "figures"

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Question Categories
# ============================================================

categories = [
    "Color",
    "Counting",
    "Object",
    "Action",
    "Location"
]


# ============================================================
# Figure 1
# E1 vs. E2: CLIP vs. LLaVA Multiple-Choice VQA
# ============================================================

clip_scores = [
    54,
    48,
    79,
    90,
    77
]

llava_scores = [
    83,
    56,
    94,
    94,
    92
]

x = np.arange(
    len(categories)
)

width = 0.36

fig, ax = plt.subplots(
    figsize=(9, 5.5)
)

bars1 = ax.bar(
    x - width / 2,
    clip_scores,
    width,
    label="CLIP"
)

bars2 = ax.bar(
    x + width / 2,
    llava_scores,
    width,
    label="LLaVA"
)

ax.set_ylabel(
    "Accuracy (%)"
)

ax.set_title(
    "CLIP vs. LLaVA on Multiple-Choice VQA\n"
    "Overall Accuracy: CLIP 69.6% vs. LLaVA 83.8%"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    categories
)

ax.set_ylim(
    0,
    105
)

ax.legend()

ax.bar_label(
    bars1,
    fmt="%.0f%%",
    padding=3
)

ax.bar_label(
    bars2,
    fmt="%.0f%%",
    padding=3
)

fig.tight_layout()

path = (
    FIGURES
    / "clip_vs_llava_by_type.png"
)

plt.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Saved:",
    path
)


# ============================================================
# Figure 2
# E3: LLaVA Open-Ended Official VQA Accuracy
# ============================================================

official_vqa_scores = [
    87.9,
    62.1,
    75.3,
    82.6,
    64.7
]

overall_vqa_accuracy = 74.5

x = np.arange(
    len(categories)
)

fig, ax = plt.subplots(
    figsize=(9, 5.5)
)

bars = ax.bar(
    x,
    official_vqa_scores,
    width=0.55,
    label="Official VQA Accuracy"
)

ax.set_ylabel(
    "Official VQA Accuracy (%)"
)

ax.set_title(
    "LLaVA Open-Ended VQA Performance by Question Type\n"
    "Overall Official VQA Accuracy: 74.5%"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    categories
)

ax.set_ylim(
    0,
    100
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3
)

ax.axhline(
    y=overall_vqa_accuracy,
    linestyle="--",
    linewidth=1.5,
    label="Overall: 74.5%"
)

ax.legend()

fig.tight_layout()

path = (
    FIGURES
    / "llava_open_scores_by_type.png"
)

plt.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Saved:",
    path
)