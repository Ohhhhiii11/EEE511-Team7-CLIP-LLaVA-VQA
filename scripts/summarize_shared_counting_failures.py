import json
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"

INPUT_FILE = (
    RESULTS_DIR
    / "shared_counting_annotations.json"
)

OUTPUT_FILE = (
    RESULTS_DIR
    / "shared_counting_summary.json"
)

FIGURE_FILE = (
    FIGURES_DIR
    / "shared_counting_failure_analysis.png"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load Annotated Shared Failures
# ============================================================

with open(INPUT_FILE, "r") as f:
    annotations = json.load(f)


# ============================================================
# Characteristics
# ============================================================

characteristic_names = [
    "occlusion",
    "small_objects",
    "crowded_scene",
    "overlapping_objects",
    "scope_sensitive",
    "other"
]

display_names = {
    "occlusion":
        "Occlusion",

    "small_objects":
        "Small Objects",

    "crowded_scene":
        "Crowded Scene",

    "overlapping_objects":
        "Overlapping Objects",

    "scope_sensitive":
        "Scope-Sensitive Question",

    "other":
        "Other / No Obvious Difficulty"
}


# ============================================================
# Validate Annotations
# ============================================================

for item in annotations:

    characteristics = item[
        "characteristics"
    ]

    for name in characteristic_names:

        if name not in characteristics:

            raise ValueError(
                f"Missing characteristic "
                f"'{name}' for question "
                f"{item['question_id']}"
            )

        if not isinstance(
            characteristics[name],
            bool
        ):

            raise ValueError(
                f"Characteristic '{name}' "
                f"for question "
                f"{item['question_id']} "
                f"is not True/False."
            )


# ============================================================
# Count Characteristics
# ============================================================

counts = Counter()

for item in annotations:

    characteristics = item[
        "characteristics"
    ]

    for name in characteristic_names:

        if characteristics[name]:
            counts[name] += 1


# ============================================================
# Build Summary
# ============================================================

total = len(annotations)

summary = {
    "total_shared_counting_failures":
        total,

    "characteristics": {}
}


for name in characteristic_names:

    count = counts[name]

    percentage = (
        count
        / total
        * 100
        if total
        else 0
    )

    summary[
        "characteristics"
    ][name] = {

        "count":
            count,

        "percentage":
            round(
                percentage,
                1
            )
    }


# ============================================================
# Save Summary JSON
# ============================================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# Print Results
# ============================================================

print("=" * 65)
print("SHARED COUNTING FAILURE ANALYSIS")
print("=" * 65)

print(
    f"\nTotal shared counting failures: "
    f"{total}"
)

print(
    "\nObservable characteristics:"
)

print("-" * 65)


for name in characteristic_names:

    data = summary[
        "characteristics"
    ][name]

    print(
        f"{display_names[name]:30s} "
        f"{data['count']:2d}/{total} "
        f"({data['percentage']:5.1f}%)"
    )


print(
    "\nNote: A question may contain multiple "
    "observable characteristics."
)


# ============================================================
# Generate Figure
# ============================================================

# Sort characteristics by frequency
sorted_names = sorted(
    characteristic_names,
    key=lambda name: counts[name],
    reverse=True
)

labels = [
    display_names[name]
    for name in sorted_names
]

percentages = [
    summary["characteristics"][name][
        "percentage"
    ]
    for name in sorted_names
]

sorted_counts = [
    summary["characteristics"][name][
        "count"
    ]
    for name in sorted_names
]


fig, ax = plt.subplots(
    figsize=(9, 5.5)
)

bars = ax.barh(
    labels,
    percentages
)

ax.invert_yaxis()

ax.set_xlabel(
    "Percentage of Shared Counting Failures (%)"
)

ax.set_title(
    "Observable Characteristics in Shared Counting Failures\n"
    f"CLIP and LLaVA (n={total})"
)

ax.set_xlim(
    0,
    max(percentages) + 15
)


# ============================================================
# Add Count and Percentage Labels
# ============================================================

for bar, count, percentage in zip(
    bars,
    sorted_counts,
    percentages
):

    ax.text(
        bar.get_width() + 1,
        bar.get_y()
        + bar.get_height() / 2,
        f"{count}/{total} "
        f"({percentage:.1f}%)",
        va="center"
    )


fig.tight_layout()


# ============================================================
# Save Figure
# ============================================================

plt.savefig(
    FIGURE_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Final Output
# ============================================================

print(
    "\nSummary saved to:"
)

print(
    OUTPUT_FILE
)

print(
    "\nFigure saved to:"
)

print(
    FIGURE_FILE
)