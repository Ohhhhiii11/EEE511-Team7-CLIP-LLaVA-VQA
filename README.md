# EEE511 Final Project — CLIP vs. LLaVA for Visual Question Answering

This project evaluates CLIP and LLaVA-1.5-7B on a balanced 500-question subset of the VQAv2 validation set.

The evaluation includes three experiments:

- E1: CLIP multiple-choice VQA
- E2: LLaVA multiple-choice VQA
- E3: LLaVA open-ended VQA

The dataset contains five question types: Color, Counting, Object, Action, and Location, with 100 questions per category.

# Project Structure

# data/

- vqa_mixed_500.json — Final balanced 500-question VQAv2 subset
- images/ — Images used in the evaluation
- vqav2/ — VQAv2 validation questions and annotations required for dataset construction and Official VQA scoring (not included; download from the official VQAv2 dataset).

# scripts/

- build_vqa_mixed_500.py — Dataset Preparation: filters VQAv2 validation questions into five categories and selects 100 questions per category. It then generates three type-specific distractors for each correct answer and saves the final 500-question dataset.
- eval_clip_mixed.py — E1: Runs CLIP multiple-choice evaluation.
- eval_llava_mixed_mc.py — E2: Runs LLaVA multiple-choice evaluation.
- eval_llava_mixed_open.py — E3: Runs LLaVA open-ended evaluation.
- score_llava_open_final.py — Computes official VQA accuracy for E3 open-ended predictions.
- summarize_final_results.py — Summarizes the final experimental results from E1, E2 and E3.
- make_final_figures.py — Generates figures used for result visualization.

# results/

Contains model predictions, evaluation scores, and the final result summary.

# figures/

Contains figures generated from the experimental results.

# Evaluation Pipeline

1. Build a balanced 500-question subset from VQAv2.
2. Evaluate CLIP using four candidate answers.
3. Evaluate LLaVA using the same multiple-choice questions and choices.
4. Evaluate LLaVA again without answer choices for open-ended VQA.
5. Compute official VQA accuracy for the open-ended predictions.
6. Summarize and visualize the final results.

# Main Results

- CLIP multiple-choice accuracy(E1): 69.6%
- LLaVA multiple-choice accuracy(E2): 83.8%
- LLaVA open-ended Official VQA Accuracy(E3): 74.5%

# Running notes

The required LLaVA environment and Python dependencies should be installed before running the evaluation scripts.

Run all scripts from the project root directory. The repository includes the final 500-question subset and the required evaluation images. The VQAv2 validation questions and annotations are not included and should be downloaded separately and placed in `data/vqav2/`.

E2 and E3 use LLaVA-1.5-7B (liuhaotian/llava-v1.5-7b). E1 uses CLIP ViT-B/32 (openai/clip-vit-base-patch32).

Model outputs may vary depending on the environment, model version, and generation settings. The files in results/ contain the final experimental runs used in our report.

# How to run

Run the scripts from the project root directory in the following order:
1. build_vqa_mixed_500.py — Prepare the 500-question dataset.
2. eval_clip_mixed.py — Run E1.
3. eval_llava_mixed_mc.py — Run E2.
4. eval_llava_mixed_open.py — Run E3.
5. score_llava_open_final.py — Compute the official VQA score for E3.
6. summarize_final_results.py — Summarize the results.
7. make_final_figures.py — Generate the final figures.
