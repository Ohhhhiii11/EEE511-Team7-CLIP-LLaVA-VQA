from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from pathlib import Path
from collections import defaultdict
import torch
import json


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "vqa_mixed_500.json"
)

IMAGE_DIR = (
    PROJECT_DIR
    / "data"
    / "images"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "results"
    / "clip_mixed_500_results.json"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load data
# ============================================================

with open(DATA_FILE, "r") as f:
    samples = json.load(f)

print(
    f"Loaded {len(samples)} "
    f"mixed VQAv2 samples"
)


# ============================================================
# Load CLIP
# ============================================================

model_name = "openai/clip-vit-base-patch32"

print("\nLoading CLIP...")

model = CLIPModel.from_pretrained(
    model_name
)

processor = CLIPProcessor.from_pretrained(
    model_name
)

model.eval()

print("CLIP loaded successfully!")


# ============================================================
# Build candidate descriptions
# ============================================================

def build_candidates(
    question,
    options,
    question_type
):

    q = question.strip().rstrip("?")
    q_lower = q.lower()


    # --------------------------------------------------------
    # COLOR
    # --------------------------------------------------------

    if question_type == "color":

        if q_lower.startswith(
            "what color is "
        ):

            subject = q[
                len("What color is "):
            ].strip()

            return [
                f"{subject.capitalize()} "
                f"is {option}."
                for option in options
            ]


        if q_lower.startswith(
            "what color are "
        ):

            subject = q[
                len("What color are "):
            ].strip()

            return [
                f"{subject.capitalize()} "
                f"are {option}."
                for option in options
            ]


    # --------------------------------------------------------
    # COUNTING
    # --------------------------------------------------------

    if question_type == "counting":

        return [
            f"{q}. There are {option}."
            for option in options
        ]


    # --------------------------------------------------------
    # ACTION
    # --------------------------------------------------------

    if question_type == "action":

        return [
            f"{q}. {option}."
            for option in options
        ]


    # --------------------------------------------------------
    # OBJECT
    # --------------------------------------------------------

    if question_type == "object":

        return [
            f"{q}. The answer is {option}."
            for option in options
        ]


    # --------------------------------------------------------
    # LOCATION
    # --------------------------------------------------------

    if question_type == "location":

        return [
            f"{q}. The answer is {option}."
            for option in options
        ]


    # --------------------------------------------------------
    # Backup
    # --------------------------------------------------------

    return [
        f"{q}. The answer is {option}."
        for option in options
    ]


# ============================================================
# Evaluation
# ============================================================

total_correct = 0

type_correct = defaultdict(int)
type_total = defaultdict(int)

results = []


for i, sample in enumerate(
    samples,
    start=1
):

    image_id = sample["image_id"]
    question = sample["question"]
    question_type = sample["type"]
    answer = sample["answer"]
    options = sample["options"]


    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image_path = (
        IMAGE_DIR
        / f"COCO_val2014_"
          f"{image_id:012d}.jpg"
    )
    
    if not image_path.exists():
        print(
        "Missing image:",
        image_path
        )
        continue

    image = Image.open(
        image_path
    ).convert("RGB")


    # --------------------------------------------------------
    # Candidate descriptions
    # --------------------------------------------------------

    candidates = build_candidates(
        question,
        options,
        question_type
    )


    # --------------------------------------------------------
    # CLIP input
    # --------------------------------------------------------

    inputs = processor(
        text=candidates,
        images=image,
        return_tensors="pt",
        padding=True
    )


    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            **inputs
        )


    probabilities = (
        outputs
        .logits_per_image[0]
        .softmax(dim=0)
    )


    prediction_index = (
        probabilities
        .argmax()
        .item()
    )

    prediction = options[
        prediction_index
    ]


    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    is_correct = (
        prediction.lower().strip()
        == answer.lower().strip()
    )


    type_total[
        question_type
    ] += 1


    if is_correct:

        total_correct += 1

        type_correct[
            question_type
        ] += 1


    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    results.append({

        "question_id":
            sample["question_id"],

        "image_id":
            image_id,

        "type":
            question_type,

        "question":
            question,

        "ground_truth":
            answer,

        "prediction":
            prediction,

        "correct":
            is_correct,

        "options":
            options,

        "candidates":
            candidates,

        "scores":
            probabilities.tolist()
    })


    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    print(
        f"[{i:3d}/{len(samples)}] "
        f"{question_type:8s} | "
        f"{'CORRECT' if is_correct else 'WRONG'}"
    )


# ============================================================
# Overall results
# ============================================================

total = len(results)

overall_accuracy = (
    total_correct
    / total
    * 100
    if total
    else 0
)


print(
    "\n"
    + "=" * 60
)

print(
    "CLIP MIXED VQAv2 "
    "500-QUESTION RESULTS"
)

print("=" * 60)


print(
    f"Overall: "
    f"{total_correct}/{total} "
    f"= {overall_accuracy:.1f}%"
)


# ============================================================
# Results by type
# ============================================================

print(
    "\nRESULTS BY QUESTION TYPE"
)

print("-" * 60)


for question_type in [
    "color",
    "counting",
    "object",
    "action",
    "location"
]:

    correct = type_correct[
        question_type
    ]

    count = type_total[
        question_type
    ]

    accuracy = (
        correct
        / count
        * 100
        if count
        else 0
    )


    print(
        f"{question_type.capitalize():10s}: "
        f"{correct}/{count} "
        f"= {accuracy:.1f}%"
    )


# ============================================================
# Save results
# ============================================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


print(
    "\nResults saved to:"
)

print(
    OUTPUT_FILE
)