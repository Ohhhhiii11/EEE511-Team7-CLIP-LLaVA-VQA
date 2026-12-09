from pathlib import Path


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_DIR / "results"
OUTPUT = RESULTS / "final_results_summary.txt"

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Final Experimental Results
# ============================================================

categories = [
    "Color",
    "Counting",
    "Object",
    "Action",
    "Location"
]

# E1: CLIP multiple-choice VQA
clip_scores = {
    "Color": 54.0,
    "Counting": 48.0,
    "Object": 79.0,
    "Action": 90.0,
    "Location": 77.0
}

clip_overall = 69.6


# E2: LLaVA multiple-choice VQA
llava_mc_scores = {
    "Color": 83.0,
    "Counting": 56.0,
    "Object": 94.0,
    "Action": 94.0,
    "Location": 92.0
}

llava_mc_overall = 83.8


# E3: LLaVA open-ended VQA
llava_open_scores = {
    "Color": 87.9,
    "Counting": 62.1,
    "Object": 75.3,
    "Action": 82.6,
    "Location": 64.7
}

llava_open_overall = 74.5


# ============================================================
# Build Summary
# ============================================================

lines = []

lines.append("=" * 70)
lines.append("EEE 511 FINAL PROJECT - RESULTS SUMMARY")
lines.append("=" * 70)
lines.append("")


# ============================================================
# E1
# ============================================================

lines.append("=" * 70)
lines.append("E1: CLIP MULTIPLE-CHOICE VQA")
lines.append("=" * 70)
lines.append("")

lines.append(
    f"Overall Accuracy: {clip_overall:.1f}%"
)

lines.append("")
lines.append("Results by Question Type:")

for category in categories:
    lines.append(
        f"{category}: {clip_scores[category]:.1f}%"
    )

lines.append("")


# ============================================================
# E2
# ============================================================

lines.append("=" * 70)
lines.append("E2: LLAVA MULTIPLE-CHOICE VQA")
lines.append("=" * 70)
lines.append("")

lines.append(
    f"Overall Accuracy: {llava_mc_overall:.1f}%"
)

lines.append("")
lines.append("Results by Question Type:")

for category in categories:
    lines.append(
        f"{category}: {llava_mc_scores[category]:.1f}%"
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


# ============================================================
# E1 vs. E2 Comparison
# ============================================================

lines.append("=" * 70)
lines.append("E1 VS. E2: MODEL COMPARISON")
lines.append("=" * 70)
lines.append("")

for category in categories:

    difference = (
        llava_mc_scores[category]
        - clip_scores[category]
    )

    lines.append(
        f"{category}: "
        f"CLIP {clip_scores[category]:.1f}% | "
        f"LLaVA {llava_mc_scores[category]:.1f}% | "
        f"Difference {difference:+.1f} points"
    )

lines.append("")

lines.append(
    "LLaVA outperformed CLIP in all five question categories."
)

lines.append(
    "Color showed the largest improvement (+29 percentage points)."
)

lines.append(
    "Counting was the weakest multiple-choice category for both models."
)

lines.append("")


# ============================================================
# E3
# ============================================================

lines.append("=" * 70)
lines.append("E3: LLAVA OPEN-ENDED VQA")
lines.append("=" * 70)
lines.append("")

lines.append(
    f"Overall Official VQA Accuracy: "
    f"{llava_open_overall:.1f}%"
)

lines.append("")
lines.append("Results by Question Type:")

for category in categories:
    lines.append(
        f"{category}: "
        f"{llava_open_scores[category]:.1f}%"
    )

lines.append("")

lines.append(
    "Color achieved the highest open-ended Official VQA Accuracy."
)

lines.append(
    "Counting and Location showed lower performance in the "
    "open-ended setting."
)

lines.append("")


# ============================================================
# Main Takeaways
# ============================================================

lines.append("=" * 70)
lines.append("MAIN TAKEAWAYS")
lines.append("=" * 70)
lines.append("")

lines.append(
    "1. LLaVA outperformed CLIP in the matched multiple-choice setting."
)

lines.append(
    f"   CLIP: {clip_overall:.1f}% | "
    f"LLaVA: {llava_mc_overall:.1f}%."
)

lines.append("")

lines.append(
    "2. LLaVA also performed well without candidate answer choices."
)

lines.append(
    f"   Open-ended Official VQA Accuracy: "
    f"{llava_open_overall:.1f}%."
)

lines.append("")

lines.append(
    "3. Performance varied across question categories."
)

lines.append(
    "   Counting remained challenging, while Color achieved the "
    "highest open-ended score."
)

lines.append("")


# ============================================================
# Save
# ============================================================

OUTPUT.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("=" * 70)
print("FINAL RESULTS SUMMARY CREATED")
print("=" * 70)

print("\nSaved to:")
print(OUTPUT)

print("\nMain Results:")
print(
    f"E1 - CLIP Multiple-Choice: "
    f"{clip_overall:.1f}%"
)

print(
    f"E2 - LLaVA Multiple-Choice: "
    f"{llava_mc_overall:.1f}%"
)

print(
    f"E3 - LLaVA Open-Ended Official VQA: "
    f"{llava_open_overall:.1f}%"
)