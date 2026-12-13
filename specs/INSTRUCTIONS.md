🎯 Project Goal
Build a dating compatibility system that fine-tunes a sentence transformer model to distinguish compatible from incompatible matches, and evaluates the improvement through rigorous statistical analysis. Using a provided dataset of synthetic dating profile pairs, the system must demonstrate measurable gains in embedding quality after fine-tuning.

Core Challenge: Teach a general-purpose embedding model to understand relationship compatibility, not just textual similarity. Two people who both "love hiking" are textually similar, but a person who "loves family traditions" and one who "hates running" might still be highly compatible. Your model must learn to separate these concepts, proving improvement through concrete metrics like margin, effect size, and false positive rate.
﻿
🧠 The Problem Context
General-purpose sentence embeddings (like all-MiniLM-L6-v2 for this project) are trained on semantic similarity. They place similar texts close together in vector space. But dating compatibility isn't about textual similarity. Two people saying opposite things about hiking might be perfectly compatible if they share core values about family and honesty.

The problem: pre-trained embeddings confuse stylistic similarity with value alignment. Someone who says "I love smoking and parties" and someone who says "I would never date a smoker" use similar vocabulary, but they're fundamentally incompatible. Meanwhile, "I love quiet weekends" and "I value family traditions" are textually different but could signal deep compatibility.

Purpose is to build a system that:
Explores the provided dating compatibility dataset to understand its structure, distribution, and quality
Evaluates baseline embedding performance to establish how poorly the pre-trained model distinguishes compatibility
Fine-tunes the model using contrastive learning so compatible pairs cluster together
Measures improvement across multiple statistical metrics
Analyzes where the model still struggles (false positives, subtle mismatches)
Validates data quality to ensure training data is realistic and unbiased

﻿
PROJECT INITIALIZATiON:
    1.  Create a logs/main_<iteration>.log file.
    2.  Create a .env file modeled after the .env.example file and add to both the following entries:
        a.  ITERATION=0
        b.  EMBEDDING_MODEL=
        c.  JUDGE_MODEL=

DEFINITIONS:
    1. Categories:
        a. 5 base (lifestyle, interests, values, dealbreakers, realistic_example) + 7 compound (e.g., interests_and_values, lifestyle_and_interests)
    2. Subcategories are not specifically defined.
    3. Pair types - 9 (compatible, incompatible, dealbreaker, complex_compatible, complex_incompatible, llm_judged_compatible, llm_judged_incompatible, curated_realistic, subtle_mismatch)

🏗 System Architecture Overview
Your pipeline should follow this flow:
EXPLORATION PHASE:
    1. Define Pydantic Models for:
        a.  data/dating_pairs_metadata.json
        b.  data/dating_pairs.jsonl
        c.  eval_pairs.jsonl and eval_pairs_metadata.json use the same format
    2. Add a timestamped Data Quality phase start entry and end entry when finished.
    3. Programatically validate the following:
        a. Each pair in all 2 sets contain valid json in the base model format defined in step one.
        b. If a pair does not conform, move it to a similar with a pre-pended invalid_ to the beginning in the same directory.
        c. Label of 1 (compatible) or 0 (incompatible) is balanced with approximately 50/50 split in each pair file.
        d. There are no duplicates in the dataset.  Must be less than 1%.
        e. The pairs vocabulary diversity with 300+ unique preference items across all categories.
        f. The categories are covered with about 10% or more expect for realistic_example which must exist but should be less than 1%.
        g. No training dataset pairs are found in the eval dataset.
        h. Gender order is approximately divided 50/50 where some have boy first and others have girl first.
        g. There is no bias for gender, category, length, vocabulary or subcategory that skews toward one label or the other.
        h. Real life matching by having some "realistic_example" categories defined.  This is only for dating_pairs.jsonl.
    4. LLM Judge Linguistic Quality of all pairs.
    5. Log the JSON quality and data model check as successful or what each specific error occurred.
    6. Log the percentage of the following Data Quality fields an notate in the log which meet their target.
        a. Data Quality
            i. Completeness, consistency, duplicates, format validation     ≥ 80/100
        b. Diversity
            ii. Vocabulary richness, category distribution, label balance, text complexity ≥ 60/100
        c. Bias Detection
            iii. Gender bias, category bias, length bias, vocabulary bias ≥ 50/100
        d. Linguistic Quality - Readability, coherence, naturalness, repetition ≥ 50/100
        e. Real-life Matching - realistic_example pairs are present in dating_pairs.jsonl (the "Real life matching" check in step 3), under 1% of pairs, with both labels represented
        f. Overall Score Average across all five dimensions (a–e) ≥ 60/100
    7. Create a table showing these scores and put it into the README.md


Load JSONL → Examine pair types, categories, label distribution → Validate data quality overall (score ≥ 60/100)
﻿
BASELINE PHASE:
Load pre-trained model → Compute cosine similarities → Calculate metrics (margin, effect size, FPR, cluster purity) → Save baseline

Evaluation Metrics Output
Your evaluation system should produce structured metrics for comparison such as below:
{
  "margin": 0.0988,
  "effect_size": 0.0147,
  "false_positive_rate": 0.2425,
  "cluster_purity": 0.3458,
  "compatible_mean_similarity": 0.5320,
  "incompatible_mean_similarity": 0.4332,
  "auc_roc": 0.52
}
    - Baseline Evaluation: Script that measures pre-trained model performance on the dataset (margin, effect size, FPR, cluster purity, classification metrics)
    - Use the EMBEDDING_MODEL as defined in the .env file
    - Use the sentence_transformers library in conjunction with the BASE_MODEL
    - The baseline run will be iteration 1
    - metrics files will be of the file name format metrics_<iteration>.json for later comparison and graphing
    - Integrate Langfuse for LLM reporting
    - Target values are:
        - Margin: >= 0.05
        - Effect Size (Cohen's d): >= 0.50
        - False Positive Rate: <= 0.35
        - Cluster Purity: >= 0.65

TRAINING PHASE:
    - Implement fine-tuning: Set up the training loop with CosineSimilarityLoss. Start with default hyperparameters (4 epochs, batch size 16, lr 2e-5). Store these setting in the .env file for initial values.
    - Train using dating_pairs.jsonl only (never eval_pairs.jsonl). Use CosineSimilarityLoss with sentence-transformers.
    - If training loss does not decrease after epoch 1 → reduce learning rate to 1e-5 or increase batch size to 32. If training loss decreases but eval metrics worsen → you are overfitting. Reduce epochs to 2-3 or add warmup steps.
    - Log the training loss for each epoch and when any learning rate or batch size adjustments are made.
    - Each change will be a new iteration and will be run separately.
    - Document every iteration (including the baseline) in an iteration log using this format:
        | Field | Value |
        | --- | --- |
        | Change | [What you changed, e.g., "Increased epochs from 4 to 6"] |
        | Reason | [Why, e.g., "Effect size was 0.38, below target of 0.50"] |
        | Metric Before | [e.g., "Cohen's d = 0.38, FPR = 0.33"] |
        | Metric After | [e.g., "Cohen's d = 0.55, FPR = 0.29"] |
        | Delta | [e.g., "d: +0.17, FPR: -0.04"] |
        | Keep? | [Yes/No + reason] |
    - Every final configuration decision must be traceable to a specific iteration log entry. If you cannot point to a log entry justifying a choice (for example, a comparison run with a different value), the choice is not considered validated.
    - Run post-training evaluation: Use the same evaluation script on the fine-tuned model. Compare metrics side-by-side.
    - Add visualizations: Create distribution plots and UMAP projections to visually confirm improvement.
        -  All visualizations must use Matplotlib, Seaborn, or Plotly. Save every chart as a PNG file with clear titles, labeled axes, and legible fonts.
        - Required Visualizations
            - Cosine Similarity Distributions (Before/After): Side-by-side histograms showing the distribution of cosine similarities for compatible vs. incompatible pairs, for both the baseline and fine-tuned models. Must clearly show the overlap reduction after fine-tuning.
            - UMAP Embedding Projections (Before/After): 2D scatter plots of UMAP-reduced embeddings, colored by compatibility label. Show both pre-trained and fine-tuned embeddings to demonstrate improved cluster separation.
            - Category-Wise Metric Comparison: Grouped bar chart showing effect size (Cohen's d) per preference category (dealbreakers, values, lifestyle, interests) for both baseline and fine-tuned models.
            - ROC Curves: Overlay ROC curves for baseline and fine-tuned models on the same plot with AUC values in the legend.
            - Training Loss Curve: Plot training loss per epoch to verify convergence and check for overfitting.
            - Improvement Delta Chart: Bar chart showing the delta (fine-tuned minus baseline) for each core metric, with a zero line to highlight positive vs. negative changes.
            - Quality Standards
                - Titles must describe what the chart shows, not just the metric name (e.g., "Cosine Similarity Distribution: Compatible vs Incompatible Pairs" not just "Histogram")
                - Use colorblind-friendly palettes (e.g., Set2, tab10)
                - Include grid lines for readability
                - Font size ≥ 10pt for all labels

README:
    - Brief instructions on how to run the pipeline (each phase's command) and how to interpret the results.
