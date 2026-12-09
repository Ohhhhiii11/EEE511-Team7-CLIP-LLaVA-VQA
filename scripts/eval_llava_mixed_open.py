import json
import torch
from pathlib import Path
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import (
    get_model_name_from_path,
    process_images,
    tokenizer_image_token
)
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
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
    / "llava_mixed_open_500_results.json"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load same 500 questions
# ============================================================

with open(DATA_FILE, "r") as f:
    samples = json.load(f)

print(
    f"Loaded {len(samples)} VQAv2 samples"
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
# Run open-ended evaluation
# ============================================================

results = []


for i, sample in enumerate(
    samples,
    start=1
):

    image_id = sample["image_id"]
    question = sample["question"]
    question_type = sample["type"]
    ground_truth = sample["answer"]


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
    # Open-ended prompt
    # NO answer choices
    # --------------------------------------------------------

    prompt_text = (
        f"{DEFAULT_IMAGE_TOKEN}\n"
        f"Question: {question}\n"
        "Answer the question with a short answer."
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
    # Generate answer
    # --------------------------------------------------------

    with torch.inference_mode():

        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=0,
            max_new_tokens=30,
            use_cache=True
        )


    output = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip()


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

        "ground_truth":
            ground_truth,

        "llava_answer":
            output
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
        f"GT={ground_truth} | "
        f"LLaVA={output}"
    )


# ============================================================
# Finished
# ============================================================

print(
    "\n"
    + "=" * 60
)

print(
    "LLaVA OPEN-ENDED "
    "VQAv2 500 GENERATION COMPLETE"
)

print("=" * 60)


print(
    f"Generated answers: "
    f"{len(results)}"
)


print(
    "\nResults saved to:"
)

print(
    OUTPUT_FILE
)