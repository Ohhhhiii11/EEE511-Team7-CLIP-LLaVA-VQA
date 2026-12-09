import json
import torch
from pathlib import Path
from collections import defaultdict
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import (
    get_model_name_from_path,
    process_images,
    tokenizer_image_token
)
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN
)
from llava.conversation import conv_templates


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
    / "llava_mixed_mc_500_results.json"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load VQAv2 500
# ============================================================

with open(DATA_FILE, "r") as f:
    samples = json.load(f)

print(
    f"Loaded {len(samples)} "
    f"VQAv2 samples"
)


# ============================================================
# Load LLaVA ONCE
# ============================================================

model_path = "liuhaotian/llava-v1.5-7b"

print("\nLoading LLaVA model...")

model_name = get_model_name_from_path(
    model_path
)

tokenizer, model, image_processor, context_len = (
    load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=model_name,
        device_map="auto"
    )
)

model.eval()

print(
    "LLaVA model loaded successfully!"
)


# ============================================================
# Statistics
# ============================================================

total_correct = 0

type_correct = defaultdict(int)
type_total = defaultdict(int)

results = []

letters = [
    "A",
    "B",
    "C",
    "D"
]


# ============================================================
# Evaluation
# ============================================================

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
    # Image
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
    # Multiple-choice prompt
    # --------------------------------------------------------

    option_lines = []

    for letter, option in zip(
        letters,
        options
    ):

        option_lines.append(
            f"{letter}. {option}"
        )

    options_text = "\n".join(
        option_lines
    )

    prompt_text = (
        f"{DEFAULT_IMAGE_TOKEN}\n"
        f"Question: {question}\n\n"
        f"{options_text}\n\n"
        "Choose the best answer based on the image. "
        "Answer with only A, B, C, or D."
    )


    # --------------------------------------------------------
    # Conversation template
    # --------------------------------------------------------

    conv = conv_templates[
        "llava_v1"
    ].copy()

    conv.append_message(
        conv.roles[0],
        prompt_text
    )

    conv.append_message(
        conv.roles[1],
        None
    )

    prompt = conv.get_prompt()


    # --------------------------------------------------------
    # Tokenize
    # --------------------------------------------------------

    input_ids = tokenizer_image_token(
        prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt"
    ).unsqueeze(0).to(
        model.device
    )


    # --------------------------------------------------------
    # Process image
    # --------------------------------------------------------

    image_tensor = process_images(
        [image],
        image_processor,
        model.config
    )

    image_tensor = image_tensor.to(
        model.device,
        dtype=torch.float16
    )


    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    with torch.inference_mode():

        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=0,
            max_new_tokens=10,
            use_cache=True
        )


    output = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip()


    # --------------------------------------------------------
    # Parse A / B / C / D
    # --------------------------------------------------------

    cleaned = output.upper().strip()

    predicted_letter = None

    for letter in letters:

        if cleaned.startswith(
            letter
        ):

            predicted_letter = letter
            break


    if predicted_letter is not None:

        prediction_index = (
            letters.index(
                predicted_letter
            )
        )

        prediction = options[
            prediction_index
        ]

    else:

        prediction = "INVALID"


    # --------------------------------------------------------
    # Compare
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

    result = {

        "question_id":
            sample["question_id"],

        "image_id":
            image_id,

        "type":
            question_type,

        "question":
            question,

        "options":
            options,

        "ground_truth":
            answer,

        "raw_output":
            output,

        "predicted_letter":
            predicted_letter,

        "prediction":
            prediction,

        "correct":
            is_correct
    }

    results.append(
        result
    )


    # --------------------------------------------------------
    # Save after EVERY question
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )


    # --------------------------------------------------------
    # Compact progress
    # --------------------------------------------------------

    print(
        f"[{i:3d}/{len(samples)}] "
        f"{question_type:8s} | "
        f"{'CORRECT' if is_correct else 'WRONG'} "
        f"| output={output}"
    )


# ============================================================
# Final results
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
    "LLaVA MULTIPLE-CHOICE "
    "VQAv2 500-QUESTION RESULTS"
)

print("=" * 60)


print(
    f"Overall: "
    f"{total_correct}/{total} "
    f"= {overall_accuracy:.1f}%"
)


# ============================================================
# Results by question type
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


print(
    "\nResults saved to:"
)

print(
    OUTPUT_FILE
)