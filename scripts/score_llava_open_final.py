import json
import re
from pathlib import Path
from collections import defaultdict, Counter


# ============================================================
# Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULT_FILE = (
    PROJECT_DIR
    / "results"
    / "llava_mixed_open_500_results.json"
)

ANNOTATION_FILE = (
    PROJECT_DIR
    / "data"
    / "vqav2"
    / "v2_mscoco_val2014_annotations.json"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "results"
    / "llava_open_500_official_scores.json"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Official-style VQA normalization
# ============================================================

CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldntve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadntve": "hadn't've",
    "hadnt've": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hedve": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "idve": "I'd've",
    "I'dve": "I'd've",
    "im": "I'm",
    "ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itdve": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightntve": "mightn't've",
    "mightnt've": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "shant": "shan't",
    "shed": "she'd",
    "shedve": "she'd've",
    "she'dve": "she'd've",
    "shes": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldntve": "shouldn't've",
    "shouldnt've": "shouldn't've",
    "somebodyd": "somebody'd",
    "somebodydve": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someonedve": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingdve": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "theredve": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theydve": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wedve": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whodve": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldntve": "wouldn't've",
    "wouldnt've": "wouldn't've",
    "yall": "y'all",
    "yallll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "youd": "you'd",
    "youdve": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've"
}

MANUAL_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10"
}

ARTICLES = {
    "a",
    "an",
    "the"
}

PERIOD_STRIP = re.compile(
    r"(?!<=\d)(\.)(?!\d)"
)

COMMA_STRIP = re.compile(
    r"(\d)(,)(\d)"
)

PUNCT = [
    ";",
    r"/",
    "[",
    "]",
    '"',
    "{",
    "}",
    "(",
    ")",
    "=",
    "+",
    "\\",
    "_",
    "-",
    ">",
    "<",
    "@",
    "`",
    ",",
    "?",
    "!"
]


# ============================================================
# Official VQA punctuation processing
# ============================================================

def process_punctuation(text):

    output = text

    for p in PUNCT:

        if (
            p + " " in text
            or " " + p in text
            or re.search(
                COMMA_STRIP,
                text
            )
        ):

            output = output.replace(
                p,
                ""
            )

        else:

            output = output.replace(
                p,
                " "
            )

    output = PERIOD_STRIP.sub(
        "",
        output
    )

    return output


# ============================================================
# Official VQA digit/article processing
# ============================================================

def process_digit_article(text):

    words = text.lower().split()

    processed = []

    for word in words:

        word = MANUAL_MAP.get(
            word,
            word
        )

        if word in ARTICLES:
            continue

        if word in CONTRACTIONS:
            word = CONTRACTIONS[word]

        processed.append(
            word
        )

    return " ".join(
        processed
    )


# ============================================================
# Normalize answer
# ============================================================

def normalize_answer(text):

    text = str(
        text
    ).strip()

    text = text.replace(
        "\n",
        " "
    )

    text = text.replace(
        "\t",
        " "
    )

    text = process_punctuation(
        text
    )

    text = process_digit_article(
        text
    )

    text = " ".join(
        text.split()
    )

    return text


# ============================================================
# Load LLaVA open-ended results
# ============================================================

with open(
    RESULT_FILE,
    "r"
) as f:

    results = json.load(f)


print(
    f"Loaded {len(results)} "
    "LLaVA open-ended results"
)


# ============================================================
# Load VQAv2 annotations
# ============================================================

with open(
    ANNOTATION_FILE,
    "r"
) as f:

    annotation_data = json.load(f)


annotation_map = {

    ann["question_id"]: ann

    for ann in annotation_data[
        "annotations"
    ]
}


print(
    f"Loaded "
    f"{len(annotation_map)} "
    "VQAv2 annotations"
)


# ============================================================
# Statistics
# ============================================================

total_vqa_score = 0.0

type_vqa_score = defaultdict(
    float
)

type_total = defaultdict(
    int
)

scored_results = []


# ============================================================
# Score every answer
# ============================================================

for i, result in enumerate(
    results,
    start=1
):

    question_id = result[
        "question_id"
    ]

    question_type = result[
        "type"
    ]

    raw_prediction = result[
        "llava_answer"
    ]


    # --------------------------------------------------------
    # Normalize prediction
    # --------------------------------------------------------

    prediction = normalize_answer(
        raw_prediction
    )


    # --------------------------------------------------------
    # Find official annotation
    # --------------------------------------------------------

    annotation = annotation_map.get(
        question_id
    )

    if annotation is None:

        print(
            "Missing annotation:",
            question_id
        )

        continue


    # --------------------------------------------------------
    # Main reference answer
    # --------------------------------------------------------

    reference = normalize_answer(
        annotation[
            "multiple_choice_answer"
        ]
    )


    # --------------------------------------------------------
    # 10 human answers
    # --------------------------------------------------------

    human_answers = [

        normalize_answer(
            answer["answer"]
        )

        for answer
        in annotation["answers"]
    ]


    # --------------------------------------------------------
    # Official VQA Accuracy
    #
    # For each of the 10 human annotators:
    #   - leave that annotator out
    #   - compare prediction with remaining 9 answers
    #   - score = min(matches / 3, 1)
    #
    # Final question score:
    # average over the 10 leave-one-out scores
    # --------------------------------------------------------

    individual_scores = []

    for idx in range(
        len(human_answers)
    ):

        other_answers = (
            human_answers[:idx]
            + human_answers[idx + 1:]
        )

        matches_other = sum(

            prediction
            == human_answer

            for human_answer
            in other_answers
        )

        score_i = min(
            matches_other / 3.0,
            1.0
        )

        individual_scores.append(
            score_i
        )


    official_vqa_score = (
        sum(individual_scores)
        / len(individual_scores)
    )


    human_matches = sum(

        prediction
        == human_answer

        for human_answer
        in human_answers
    )


    # --------------------------------------------------------
    # Update statistics
    # --------------------------------------------------------

    total_vqa_score += (
        official_vqa_score
    )


    type_vqa_score[
        question_type
    ] += official_vqa_score


    type_total[
        question_type
    ] += 1


    # --------------------------------------------------------
    # Save detailed result
    # --------------------------------------------------------

    scored_results.append({

        **result,

        "normalized_prediction":
            prediction,

        "normalized_reference":
            reference,

        "human_answers":
            human_answers,

        "human_answer_counts":
            dict(
                Counter(
                    human_answers
                )
            ),

        "human_matches":
            human_matches,

        "official_vqa_accuracy":
            official_vqa_score,

        "leave_one_out_scores":
            individual_scores
    })


    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (
        i % 50 == 0
        or i == len(results)
    ):

        print(
            f"Scored "
            f"{i}/{len(results)}"
        )


# ============================================================
# Overall results
# ============================================================

total = len(
    scored_results
)


official_vqa_accuracy = (
    total_vqa_score
    / total
    * 100
    if total
    else 0
)


print(
    "\n"
    + "=" * 70
)

print(
    "LLaVA OPEN-ENDED "
    "VQAv2 500 OFFICIAL EVALUATION"
)

print("=" * 70)


print(
    f"Official VQA Accuracy: "
    f"{official_vqa_accuracy:.1f}"
)


# ============================================================
# Results by question type
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "RESULTS BY QUESTION TYPE"
)

print("=" * 70)


for question_type in [
    "color",
    "counting",
    "object",
    "action",
    "location"
]:

    count = type_total[
        question_type
    ]


    official_pct = (
        type_vqa_score[
            question_type
        ]
        / count
        * 100
        if count
        else 0
    )


    print(
        f"\n"
        f"{question_type.capitalize()}"
    )


    print(
        f"Official VQA Accuracy: "
        f"{official_pct:.1f}"
    )


# ============================================================
# Save
# ============================================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        scored_results,
        f,
        indent=4
    )


print(
    "\n"
    + "=" * 70
)

print(
    "Results saved to:"
)

print(
    OUTPUT_FILE
)