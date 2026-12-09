import json
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CLIP_FILE = (
    RESULTS_DIR
    / "clip_mixed_500_results.json"
)

LLAVA_MC_FILE = (
    RESULTS_DIR
    / "llava_mixed_mc_500_results.json"
)

LLAVA_OPEN_FILE = (
    RESULTS_DIR
    / "llava_open_500_official_scores.json"
)


# ============================================================
# Load Results
# ============================================================

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


clip_results = load_json(CLIP_FILE)
llava_mc_results = load_json(LLAVA_MC_FILE)
llava_open_results = load_json(LLAVA_OPEN_FILE)


categories = [
    "color",
    "counting",
    "object",
    "action",
    "location"
]

category_labels = [
    "Color",
    "Counting",
    "Object",
    "Action",
    "Location"
]


# ============================================================
# Calculate Multiple-Choice Accuracy
# ============================================================

def calculate_mc_accuracy(results):

    total = len(results)

    total_correct = sum(
        1
        for item in results
        if item["correct"]
    )

    type_correct = defaultdict(int)
    type_total = defaultdict(int)

    for item in results:

        question_type = item["type"]

        type_total[question_type] += 1

        if item["correct"]:
            type_correct[question_type] += 1

    overall = (
        total_correct / total * 100
        if total
        else 0
    )

    by_type = []

    for question_type in categories:

        count = type_total[question_type]

        accuracy = (
            type_correct[question_type]
            / count
            * 100
            if count
            else 0
        )

        by_type.append(
            accuracy
        )

    return overall, by_type


clip_overall, clip_scores = (
    calculate_mc_accuracy(
        clip_results
    )
)

llava_mc_overall, llava_scores = (
    calculate_mc_accuracy(
        llava_mc_results
    )
)


# ============================================================
# Calculate Open-Ended Official VQA Accuracy
# ============================================================

def calculate_open_accuracy(results):

    total = len(results)

    overall = (
        sum(
            item["official_vqa_accuracy"]
            for item in results
        )
        / total
        * 100
        if total
        else 0
    )

    type_scores = defaultdict(float)
    type_total = defaultdict(int)

    for item in results:

        question_type = item["type"]

        type_scores[question_type] += (
            item["official_vqa_accuracy"]
        )

        type_total[question_type] += 1

    by_type = []

    for question_type in categories:

        count = type_total[question_type]

        accuracy = (
            type_scores[question_type]
            / count
            * 100
            if count
            else 0
        )

        by_type.append(
            accuracy
        )

    return overall, by_type


llava_open_overall, official_vqa_scores = (
    calculate_open_accuracy(
        llava_open_results
    )
)


# ============================================================
# Figure 1
# E1 vs. E2: CLIP vs. LLaVA Multiple-Choice VQA
# ============================================================

x = np.arange(
    len(category_labels)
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
    f"Overall Accuracy: "
    f"CLIP {clip_overall:.1f}% vs. "
    f"LLaVA {llava_mc_overall:.1f}%"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    category_labels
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

figure1_path = (
    FIGURES_DIR
    / "clip_vs_llava_by_type.png"
)

plt.savefig(
    figure1_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Saved:",
    figure1_path
)


# ============================================================
# Figure 2
# E3: LLaVA Open-Ended Official VQA Accuracy
# ============================================================

x = np.arange(
    len(category_labels)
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
    f"Overall Official VQA Accuracy: "
    f"{llava_open_overall:.1f}%"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    category_labels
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
    y=llava_open_overall,
    linestyle="--",
    linewidth=1.5,
    label=f"Overall: {llava_open_overall:.1f}%"
)

ax.legend()

fig.tight_layout()

figure2_path = (
    FIGURES_DIR
    / "llava_open_scores_by_type.png"
)

plt.savefig(
    figure2_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Saved:",
    figure2_path
)


# ============================================================
# Final Summary
# ============================================================

print(
    "\nFinal Results:"
)

print(
    f"E1 - CLIP MC: "
    f"{clip_overall:.1f}%"
)

print(
    f"E2 - LLaVA MC: "
    f"{llava_mc_overall:.1f}%"
)

print(
    f"E3 - LLaVA Open Official VQA: "
    f"{llava_open_overall:.1f}%"
)