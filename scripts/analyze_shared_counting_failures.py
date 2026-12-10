import json
import shutil
from pathlib import Path


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"
IMAGE_DIR = PROJECT_DIR / "data" / "images"

CLIP_FILE = RESULTS_DIR / "clip_mixed_500_results.json"
LLAVA_FILE = RESULTS_DIR / "llava_mixed_mc_500_results.json"

OUTPUT_FILE = RESULTS_DIR / "shared_counting_failures.json"

FAILURE_IMAGE_DIR = (
    RESULTS_DIR
    / "shared_counting_failure_images"
)

FAILURE_IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load Results
# ============================================================

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


clip_results = load_json(CLIP_FILE)
llava_results = load_json(LLAVA_FILE)


# ============================================================
# Get Counting Results
# ============================================================

clip_counting = {
    item["question_id"]: item
    for item in clip_results
    if item["type"] == "counting"
}

llava_counting = {
    item["question_id"]: item
    for item in llava_results
    if item["type"] == "counting"
}


# ============================================================
# Find Shared Counting Failures
# ============================================================

shared_failures = []


for question_id, clip_item in clip_counting.items():

    llava_item = llava_counting.get(question_id)

    if llava_item is None:
        continue

    # Keep only questions both models answered incorrectly
    if clip_item["correct"] or llava_item["correct"]:
        continue

    image_id = clip_item["image_id"]

    image_file = (
        f"COCO_val2014_{image_id:012d}.jpg"
    )

    shared_failures.append({
        "question_id": question_id,
        "image_id": image_id,
        "image_file": image_file,
        "question": clip_item["question"],
        "ground_truth": clip_item["ground_truth"],
        "options": clip_item["options"],
        "clip_prediction": clip_item["prediction"],
        "llava_prediction": llava_item["prediction"],

        "characteristics": {
            "occlusion": None,
            "small_objects": None,
            "crowded_scene": None,
            "overlapping_objects": None,
            "scope_sensitive": None,
            "other": None
        },

        "notes": ""
    })

    # --------------------------------------------------------
    # Copy image for this shared failure
    # --------------------------------------------------------

    source_image = IMAGE_DIR / image_file

    destination_image = (
        FAILURE_IMAGE_DIR
        / f"{question_id}_{image_file}"
    )

    if source_image.exists():

        shutil.copy2(
            source_image,
            destination_image
        )

    else:

        print(
            "Missing image:",
            source_image
        )


# ============================================================
# Save JSON
# ============================================================

with open(OUTPUT_FILE, "w") as f:
    json.dump(
        shared_failures,
        f,
        indent=4
    )


# ============================================================
# Summary
# ============================================================

print("=" * 60)
print("SHARED COUNTING FAILURE ANALYSIS")
print("=" * 60)

print(
    f"Shared Counting Failures: "
    f"{len(shared_failures)}"
)

print(
    f"Images copied: "
    f"{len(list(FAILURE_IMAGE_DIR.glob('*.jpg')))}"
)

print("\nJSON saved to:")
print(OUTPUT_FILE)

print("\nImages saved to:")
print(FAILURE_IMAGE_DIR)