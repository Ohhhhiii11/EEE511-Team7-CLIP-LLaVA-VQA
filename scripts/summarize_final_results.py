import json
from pathlib import Path
from collections import defaultdict


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

CLIP_FILE = RESULTS_DIR / "clip_mixed_500_results.json"
LLAVA_MC_FILE = RESULTS_DIR / "llava_mixed_mc_500_results.json"
LLAVA_OPEN_FILE = RESULTS_DIR / "llava_open_500_official_scores.json"

OUTPUT_FILE = RESULTS_DIR / "final_results_summary.txt"


# ============================================================
# Load JSON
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


# ============================================================
# E1 / E2 Multiple-Choice Accuracy
# ============================================================

def calculate_mc_accuracy(results):

    total = len(results)
    total_correct = sum(
        1 for item in results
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

    by_type = {}

    for question_type in categories:

        count = type_total[question_type]

        by_type[question_type] = (
            type_correct[question_type]
            / count
            * 100
            if count
            else 0
        )

    return overall, by_type


clip_overall, clip_by_type = (
    calculate_mc_accuracy(clip_results)
)

llava_mc_overall, llava_mc_by_type = (
    calculate_mc_accuracy(llava_mc_results)
)


# ============================================================
# E3 Official VQA Accuracy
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

    by_type = {}

    for question_type in categories:

        count = type_total[question_type]

        by_type[question_type] = (
            type_scores[question_type]
            / count
            * 100
            if count
            else 0
        )

    return overall, by_type


llava_open_overall, llava_open_by_type = (
    calculate_open_accuracy(llava_open_results)
)


# ============================================================
# Build Summary
# ============================================================

lines = []

lines.append("=" * 70)
lines.append("EEE 511 FINAL PROJECT - RESULTS SUMMARY")
lines.append("=" * 70)
lines.append("")


# E1
lines.append("E1: CLIP MULTIPLE-CHOICE VQA")
lines.append("-" * 70)

lines.append(
    f"Overall Accuracy: {clip_overall:.1f}%"
)

for question_type in categories:

    lines.append(
        f"{question_type.capitalize():10s}: "
        f"{clip_by_type[question_type]:.1f}%"
    )

lines.append("")


# E2
lines.append("E2: LLAVA MULTIPLE-CHOICE VQA")
lines.append("-" * 70)

lines.append(
    f"Overall Accuracy: {llava_mc_overall:.1f}%"
)

for question_type in categories:

    lines.append(
        f"{question_type.capitalize():10s}: "
        f"{llava_mc_by_type[question_type]:.1f}%"
    )

lines.append("")

improvement = (
    llava_mc_overall
    - clip_overall
)

lines.append(
    f"LLaVA improvement over CLIP: "
    f"+{improvement:.1f} percentage points"
)

lines.append("")


# E1 vs. E2
lines.append("E1 VS. E2: MODEL COMPARISON")
lines.append("-" * 70)

for question_type in categories:

    difference = (
        llava_mc_by_type[question_type]
        - clip_by_type[question_type]
    )

    lines.append(
        f"{question_type.capitalize():10s}: "
        f"CLIP {clip_by_type[question_type]:.1f}% | "
        f"LLaVA {llava_mc_by_type[question_type]:.1f}% | "
        f"Difference {difference:+.1f} points"
    )

lines.append("")


# E3
lines.append("E3: LLAVA OPEN-ENDED VQA")
lines.append("-" * 70)

lines.append(
    f"Overall Official VQA Accuracy: "
    f"{llava_open_overall:.1f}%"
)

for question_type in categories:

    lines.append(
        f"{question_type.capitalize():10s}: "
        f"{llava_open_by_type[question_type]:.1f}%"
    )

lines.append("")


# ============================================================
# Save
# ============================================================

OUTPUT_FILE.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


print("=" * 70)
print("FINAL RESULTS SUMMARY CREATED")
print("=" * 70)

print(f"\nE1 - CLIP MC: {clip_overall:.1f}%")
print(f"E2 - LLaVA MC: {llava_mc_overall:.1f}%")
print(
    f"E3 - LLaVA Open Official VQA: "
    f"{llava_open_overall:.1f}%"
)

print("\nSaved to:")
print(OUTPUT_FILE)