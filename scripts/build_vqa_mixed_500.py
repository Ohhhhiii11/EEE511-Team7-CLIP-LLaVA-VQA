import json
import random
import re
from pathlib import Path
from collections import Counter, defaultdict

random.seed(42)

# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

VQA_SOURCE = (
    PROJECT_DIR
    / "data"
    / "vqav2"
)

QUESTION_FILE = (
    VQA_SOURCE
    / "v2_OpenEnded_mscoco_val2014_questions.json"
)

ANNOTATION_FILE = (
    VQA_SOURCE
    / "v2_mscoco_val2014_annotations.json"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "vqa_mixed_500.json"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_PER_TYPE = 100


# ============================================================
# Controlled pools
# ============================================================

COLORS = [
    "black", "white", "red", "blue", "green",
    "yellow", "orange", "brown", "gray",
    "pink", "purple"
]

ANIMALS = [
    "dog", "cat", "horse", "cow", "giraffe",
    "zebra", "bear", "bird", "elephant",
    "sheep", "goat", "bison", "buffalo"
]

HOLDING_OBJECTS = [
    "bag", "phone", "umbrella", "bottle",
    "cup", "book", "camera", "racket",
    "ball", "food", "plate", "box"
]

GENERAL_OBJECTS = [
    "chair", "table", "bag", "phone",
    "bicycle", "car", "clock", "book",
    "cup", "bottle", "sign", "backpack",
    "helmet", "purse", "shirt", "camera",
    "train", "boat", "food", "graffiti"
]

ACTIONS = [
    "walking", "running", "sitting", "standing",
    "eating", "drinking", "talking on phone",
    "riding", "skiing", "snowboarding",
    "playing tennis", "taking photo",
    "reading", "writing", "driving",
    "flying kite", "watching", "holding phone"
]

LOCATIONS = [
    "street", "field", "water", "sidewalk",
    "parking lot", "beach", "woods", "forest",
    "on wall", "on ground", "inside building",
    "on road", "on floor", "on table",
    "in room", "outside", "park",
    "bike rack", "bench", "backpack"
]


# ============================================================
# Load VQAv2
# ============================================================

print("Loading VQAv2...")

with open(QUESTION_FILE, "r") as f:
    question_data = json.load(f)

with open(ANNOTATION_FILE, "r") as f:
    annotation_data = json.load(f)

questions = {
    q["question_id"]: q
    for q in question_data["questions"]
}

annotations = {
    a["question_id"]: a
    for a in annotation_data["annotations"]
}

print("Questions:", len(questions))
print("Annotations:", len(annotations))


# ============================================================
# Normalize answer
# ============================================================

def normalize_answer(text):

    text = str(text).lower().strip()

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    words = [
        w for w in text.split()
        if w not in ["a", "an", "the"]
    ]

    return " ".join(words)


# ============================================================
# Get majority VQA answer
# ============================================================

def get_majority_answer(annotation):

    answers = [
        normalize_answer(x["answer"])
        for x in annotation["answers"]
    ]

    counts = Counter(answers)

    answer, count = counts.most_common(1)[0]

    return answer, count


# ============================================================
# Classify question
# ============================================================

def classify_question(question):

    q = question.lower().strip()

    # Color
    if q.startswith("what color"):
        return "color"

    # Counting
    if q.startswith("how many"):
        return "counting"

    # Action
    if (
        q.startswith("what is the man doing")
        or q.startswith("what is the woman doing")
        or q.startswith("what is the person doing")
        or q.startswith("what are the people doing")
        or q.startswith("what is he doing")
        or q.startswith("what is she doing")
    ):
        return "action"

    # Location
    if (
        q.startswith("where is")
        or q.startswith("where are")
        or q.startswith("where was")
        or q.startswith("where were")
    ):
        return "location"

    # Object
    if (
        q.startswith("what is on")
        or q.startswith("what is in")
        or q.startswith("what are on")
        or q.startswith("what are in")
        or " holding" in q
        or " object" in q
        or " animal" in q
    ):
        return "object"

    return None


# ============================================================
# Validate answer
# ============================================================

def valid_answer(question_type, answer):

    if not answer:
        return False

    # Keep answers short
    if len(answer.split()) > 4:
        return False

    if question_type == "color":

        return answer in COLORS

    if question_type == "counting":

        try:
            value = int(answer)
        except ValueError:
            return False

        return 0 <= value <= 20

    return True


# ============================================================
# Build candidate pools
# ============================================================

pools = defaultdict(list)

for question_id, q_item in questions.items():

    if question_id not in annotations:
        continue

    question = q_item["question"]

    question_type = classify_question(
        question
    )

    if question_type is None:
        continue

    annotation = annotations[
        question_id
    ]

    answer, agreement = (
        get_majority_answer(
            annotation
        )
    )

    if not valid_answer(
        question_type,
        answer
    ):
        continue

    # Require at least 3/10 annotators
    # to agree with the majority answer.
    if agreement < 3:
        continue

    pools[question_type].append({
        "question_id": question_id,
        "image_id": q_item["image_id"],
        "question": question,
        "type": question_type,
        "answer": answer,
        "agreement": agreement
    })


# ============================================================
# Show candidate counts
# ============================================================

print("\nCandidate pool sizes:")

for t in [
    "color",
    "counting",
    "object",
    "action",
    "location"
]:

    print(
        f"{t.capitalize():10s}: "
        f"{len(pools[t])}"
    )


# ============================================================
# Choose distractors
# ============================================================

def choose_distractors(
    pool,
    answer,
    n=3
):

    possible = [
        x
        for x in pool
        if x.lower() != answer.lower()
    ]

    possible = list(
        dict.fromkeys(possible)
    )

    if len(possible) < n:
        return None

    return random.sample(
        possible,
        n
    )


# ============================================================
# Build four choices
# ============================================================

def build_options(sample):

    question = (
        sample["question"]
        .lower()
        .strip()
    )

    question_type = sample["type"]

    answer = (
        sample["answer"]
        .lower()
        .strip()
    )


    # --------------------------------------------------------
    # Color
    # --------------------------------------------------------

    if question_type == "color":

        distractors = choose_distractors(
            COLORS,
            answer
        )


    # --------------------------------------------------------
    # Counting
    # --------------------------------------------------------

    elif question_type == "counting":

        number = int(answer)

        nearby = []

        for distance in [
            1, 2, 3, 4
        ]:

            lower = number - distance
            upper = number + distance

            if lower >= 0:
                nearby.append(
                    str(lower)
                )

            if upper <= 20:
                nearby.append(
                    str(upper)
                )

        distractors = choose_distractors(
            nearby,
            answer
        )


    # --------------------------------------------------------
    # Object
    # --------------------------------------------------------

    elif question_type == "object":

        if "animal" in question:
            base_pool = ANIMALS

        elif "holding" in question:
            base_pool = HOLDING_OBJECTS

        else:
            base_pool = GENERAL_OBJECTS

        base_pool = list(
            dict.fromkeys(
                base_pool + [answer]
            )
        )

        distractors = choose_distractors(
            base_pool,
            answer
        )


    # --------------------------------------------------------
    # Action
    # --------------------------------------------------------

    elif question_type == "action":

        pool = list(
            dict.fromkeys(
                ACTIONS + [answer]
            )
        )

        distractors = choose_distractors(
            pool,
            answer
        )


    # --------------------------------------------------------
    # Location
    # --------------------------------------------------------

    elif question_type == "location":

        pool = list(
            dict.fromkeys(
                LOCATIONS + [answer]
            )
        )

        distractors = choose_distractors(
            pool,
            answer
        )

    else:
        return None


    if distractors is None:
        return None


    options = [
        answer,
        *distractors
    ]

    random.shuffle(
        options
    )

    return options


# ============================================================
# Select 100 per category
# ============================================================

final_samples = []

for question_type in [
    "color",
    "counting",
    "object",
    "action",
    "location"
]:

    candidates = pools[
        question_type
    ].copy()

    # Shuffle with fixed seed
    random.shuffle(
        candidates
    )

    selected = []

    for sample in candidates:

        options = build_options(
            sample
        )

        if options is None:
            continue

        sample = sample.copy()

        sample["options"] = options

        selected.append(
            sample
        )

        if (
            len(selected)
            == TARGET_PER_TYPE
        ):
            break


    print(
        f"{question_type.capitalize():10s}: "
        f"selected {len(selected)}"
    )


    if len(selected) < TARGET_PER_TYPE:

        raise RuntimeError(
            f"Could only find "
            f"{len(selected)} valid "
            f"{question_type} questions; "
            f"need {TARGET_PER_TYPE}."
        )


    final_samples.extend(
        selected
    )


# ============================================================
# Shuffle final 500
# ============================================================

random.shuffle(
    final_samples
)


# ============================================================
# Final validation
# ============================================================

assert len(final_samples) == 500

type_counts = Counter(
    x["type"]
    for x in final_samples
)

for t in [
    "color",
    "counting",
    "object",
    "action",
    "location"
]:

    assert type_counts[t] == 100


for sample in final_samples:

    assert len(
        sample["options"]
    ) == 4

    assert (
        sample["answer"]
        in sample["options"]
    )

    assert len(
        set(sample["options"])
    ) == 4


# ============================================================
# Save
# ============================================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        final_samples,
        f,
        indent=4
    )


# ============================================================
# Summary
# ============================================================

print("\n" + "=" * 60)

print(
    "VQAv2 MIXED 500 DATASET CREATED"
)

print("=" * 60)

print(
    "Total:",
    len(final_samples)
)

print(
    "Types:",
    dict(type_counts)
)

print("\nSaved to:")
print(OUTPUT_FILE)


# ============================================================
# Preview
# ============================================================

print("\nFirst 10 samples:")

for sample in final_samples[:10]:

    print("\n" + "-" * 60)

    print(
        "ID:",
        sample["question_id"]
    )

    print(
        "Type:",
        sample["type"]
    )

    print(
        "Question:",
        sample["question"]
    )

    print(
        "Answer:",
        sample["answer"]
    )

    print(
        "Options:",
        sample["options"]
    )