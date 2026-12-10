# EEE511 Final Project — CLIP vs. LLaVA for Visual Question Answering

This project evaluates CLIP and LLaVA-1.5-7B on a balanced 500-question subset of the VQAv2 validation set.

The evaluation includes three experiments:

- E1: CLIP multiple-choice VQA
- E2: LLaVA multiple-choice VQA
- E3: LLaVA open-ended VQA

The dataset contains five question types: Color, Counting, Object, Action, and Location, with 100 questions per category.

## Project Structure

### data/

- `vqa_mixed_500.json` — Final balanced 500-question VQAv2 subset.
- `images/` — COCO validation images used in E1, E2, and E3.
- `vqav2/` — VQAv2 validation questions and annotations required for dataset construction and Official VQA scoring. These files are not included in the repository.

### scripts/

- `build_vqa_mixed_500.py` — Dataset Preparation: Filters the VQAv2 validation set into five question categories (Color, Counting, Object, Action, and Location), selects 100 questions from each category to create a balanced 500-question subset, and generates three type-specific distractors for each correct answer to construct four-option multiple-choice questions.
- `eval_clip_mixed.py` — Runs E1: CLIP multiple-choice VQA.
- `eval_llava_mixed_mc.py` — Runs E2: LLaVA multiple-choice VQA.
- `eval_llava_mixed_open.py` — Runs E3: LLaVA open-ended VQA.
- `score_llava_open_final.py` — Computes Official VQA Accuracy for E3.
- `summarize_final_results.py` — Summarizes the final E1, E2, and E3 results.
- `make_final_figures.py` — Generates the main experimental figures.
- `analyze_shared_counting_failures.py` — Identifies Counting questions answered incorrectly by both CLIP and LLaVA.
- `summarize_shared_counting_failures.py` — Summarizes the annotated shared Counting failures and generates the failure-analysis figure.

### results/

Contains model predictions, evaluation scores, final summaries, and the shared Counting failure analysis.

- `shared_counting_failures.json` — The 26 Counting questions answered incorrectly by both CLIP and LLaVA.
- `shared_counting_failure_images/` — Images corresponding to the 26 shared Counting failures.
- `shared_counting_annotations.json` — Qualitative annotations of observable image- and question-level characteristics in the shared failures.
- `shared_counting_summary.json` — Summary statistics computed from the qualitative annotations.

### figures/

Contains figures generated from the experimental results, including the shared Counting failure analysis.

## Evaluation Pipeline

1. Build a balanced 500-question subset from VQAv2.
2. Run E1: CLIP multiple-choice VQA.
3. Run E2: LLaVA multiple-choice VQA using the same questions and answer choices.
4. Run E3: LLaVA open-ended VQA without answer choices.
5. Compute Official VQA Accuracy for E3.
6. Summarize and visualize the final experimental results.
7. Analyze shared Counting failures between CLIP and LLaVA.

## Main Results

- CLIP multiple-choice accuracy (E1): 69.6%
- LLaVA multiple-choice accuracy (E2): 83.8%
- LLaVA open-ended Official VQA Accuracy (E3): 74.5%

## Shared Counting Failure Analysis

Counting was the weakest multiple-choice category for both models. CLIP achieved 48% accuracy and LLaVA achieved 56% accuracy on the 100 Counting questions.

To further examine this behavior, we identified 26 Counting questions that were answered incorrectly by both models. Rather than assigning causal explanations for the model errors, we manually inspected these shared failures and annotated observable image- and question-level characteristics.

The analysis considers the following characteristics:

- Small objects
- Crowded scenes
- Overlapping objects
- Occlusion
- Scope-sensitive questions
- Other / no obvious difficulty

A question may contain multiple characteristics.

Among the 26 shared Counting failures:

- Small objects: 12/26 (46.2%)
- Crowded scenes: 11/26 (42.3%)
- Scope-sensitive questions: 10/26 (38.5%)
- Overlapping objects: 9/26 (34.6%)
- Occlusion: 7/26 (26.9%)
- Other / no obvious difficulty: 2/26 (7.7%)

These values describe characteristics observed in the shared failures and should not be interpreted as proven causal explanations of model errors.

## Running Notes

The required LLaVA environment and Python dependencies should be installed before running the evaluation scripts.

Run all scripts from the project root directory. The repository includes the final 500-question subset and the required evaluation images.

The VQAv2 validation questions and annotations are not included and should be downloaded separately and placed in `data/vqav2/`.

E1 uses CLIP ViT-B/32 (`openai/clip-vit-base-patch32`).

E2 and E3 use LLaVA-1.5-7B (`liuhaotian/llava-v1.5-7b`).

Model outputs may vary depending on the environment, model version, and generation settings. The files in `results/` contain the final experimental runs used in our report.

## How to Run

Run the scripts from the project root directory in the following order:

1. `build_vqa_mixed_500.py` — Build the balanced 500-question dataset and generate four-option multiple-choice questions.
2. `eval_clip_mixed.py` — Run E1.
3. `eval_llava_mixed_mc.py` — Run E2.
4. `eval_llava_mixed_open.py` — Run E3.
5. `score_llava_open_final.py` — Compute Official VQA Accuracy for E3.
6. `summarize_final_results.py` — Summarize the final results.
7. `make_final_figures.py` — Generate the main experimental figures.
8. `analyze_shared_counting_failures.py` — Extract the Counting questions answered incorrectly by both models and collect the corresponding images for qualitative analysis.
9. `summarize_shared_counting_failures.py` — Read the qualitative annotations in `shared_counting_annotations.json`, compute summary statistics, and generate the shared-failure analysis figure.

The qualitative annotations used for the shared Counting failure analysis are stored in `results/shared_counting_annotations.json`.
