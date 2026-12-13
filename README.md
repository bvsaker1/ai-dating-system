# AI Dating Compatibility

Uses the [dipenbhuva/dating-compatibility-pairs](https://huggingface.co/datasets/dipenbhuva/dating-compatibility-pairs)
dataset (train: 6,000 rows, eval: 1,469; columns `text_1`, `text_2`, `label`, `category`, `subcategory`, `pair_type`).

## Setup

```bash
/opt/homebrew/opt/python@3.14/bin/python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
cp .env.example .env   # then add your keys

# The dataset (gitignored), cloned into DATA_DIR
git clone https://huggingface.co/datasets/dipenbhuva/dating-compatibility-pairs data/dating-compatibility-pairs
```

`.env` sets `ITERATION` (names the log and reports), `EMBEDDING_MODEL`, `JUDGE_MODEL` and the
OpenRouter key used by the judge.

## Running the pipeline

```bash
python src/init_project.py            # Phase 0: creates logs/main_<ITERATION>.log, checks settings
python src/explore.py --skip-judge    # Phase 1, free: programmatic checks only
python src/explore.py --sample 40     # Phase 1, trial: judge 40 pairs (~$0.001)
python src/explore.py                 # Phase 1, full: judge every pair (~$0.15 the first time)
python src/baseline.py                # Phase 2 (ITERATION=1): pre-trained model metrics
python src/train.py                   # Phase 3 (ITERATION=2+): fine-tune, evaluate, log (~3.5 min on Apple GPU)
python src/train.py --reason "..."    #   ...with the Reason for the iteration log entry
python src/visualize.py               # the six charts: baseline vs the best kept iteration
python src/evaluate.py --model models/finetuned_2   # re-score any saved model
pytest -m "not slow"                  # tests; no network calls
```

Iterations: **0** = setup and data quality, **1** = baseline, **2+** = fine-tuning runs. Set
`ITERATION` in `.env` before each run; each iteration has its own `logs/main_<n>.log`, and
`logs/iteration_log.md` records what changed between iterations.

**Running a new fine-tuning iteration:** change one setting in `.env` (`EPOCHS`, `BATCH_SIZE`,
`LEARNING_RATE` or `WARMUP_RATIO`), increase `ITERATION`, and run `python src/train.py`. Every
iteration starts again from the pre-trained model. The run ends by printing which rule fired and
what to try next:

- loss didn't fall from epoch 1 to 2 → training stops; lower the learning rate to 1e-5, then try batch size 32
- loss fell but eval got worse, or train AUC is more than 0.05 above eval AUC (overfitting) → fewer epochs (4 → 3 → 2), then warmup 0.1
- loss levelled off at a later epoch → training stops; use fewer epochs

`explore.py` writes the run log (`logs/main_<ITERATION>.log`), a JSON report
(`reports/data_quality_<ITERATION>.json`) and the table below. It exits with code 1 if the
Overall score is under 60, so later phases don't run on bad data. Judge scores are cached in
`data/judgments/`, so reruns only pay for pairs not judged before.

### What the Data Quality scores mean

Each dimension is the average of its components, each out of 100. Scores cover train and eval combined.

- **Data Quality:** rows complete, rows valid, rows that aren't duplicates, and rows whose label agrees with their `pair_type`.
- **Diversity:** preference items found (≥300 scores 100), spread across categories, label balance, and variety of statement lengths.
- **Bias Detection:** how little the label can be predicted from first-speaker gender, category, subcategory, length or word choice (100 = not at all). Subcategory scores low by design, because most subcategories carry only one label.
- **Linguistic Quality:** the LLM judge's readability, coherence, naturalness and repetition ratings (1–10, scaled to 100).
- **Real-life Matching:** realistic examples exist in train, make up under 1% of it, and include both labels.

## Layout

- `src/` — code (on the import path for tests via `pytest.ini`)
- `tests/` — pytest tests (`pytest -m "not slow"`)
- `data/` — local dataset exports and generated files (gitignored)
- `logs/` — run logs
- `specs/` — the project brief (`INSTRUCTIONS.md`) and the implementation plan (`plan.md`)
- `templates/` — prompt templates
- `reports/` — metrics JSON, per-pair similarities CSV, `charts/`
- `models/` — fine-tuned models (gitignored)

## Data Quality

<!-- DQ_TABLE_START -->
Iteration 0, 2026-12-05. Scores out of 100; run `python src/explore.py` to regenerate.

| Dimension | Score | Target | Result |
| --- | ---: | ---: | --- |
| Data Quality | 99.7 | ≥ 80 | ✅ Pass |
| Diversity | 88.4 | ≥ 60 | ✅ Pass |
| Bias Detection | 79.5 | ≥ 50 | ✅ Pass |
| Linguistic Quality | 89.9 | ≥ 50 | ✅ Pass |
| Real-life Matching | 100.0 | — | — |
| **Overall** | 91.5 | ≥ 60 | ✅ Pass |
<!-- DQ_TABLE_END -->

## Baseline (iteration 1)

Pre-trained `all-MiniLM-L6-v2` on the 1,469 eval pairs, before any fine-tuning
(`reports/base_metrics.json`; 95% bootstrap intervals in brackets).

| Metric | Baseline | What it means |
| --- | ---: | --- |
| Compatible mean similarity | 0.435 | Average cosine similarity of compatible pairs |
| Incompatible mean similarity | 0.514 | …and of incompatible pairs |
| Margin | −0.079 [−0.101, −0.057] | Compatible minus incompatible: **negative**, the wrong way round |
| Effect size (Cohen's d) | −0.364 [−0.475, −0.264] | Margin relative to the spread; a small-to-medium effect in the wrong direction |
| False positive rate (≥ 0.5) | 0.480 [0.446, 0.515] | Share of incompatible pairs the model would call compatible |
| Cluster purity | 0.599 | 0.5 = the two similarity clusters don't follow the labels at all; 1 = they match perfectly |
| AUC-ROC | 0.401 [0.372, 0.430] | 0.5 = chance; below 0.5 means ranking by similarity is worse than random |

**Takeaway:** the pre-trained model rates *incompatible* pairs as more similar than compatible
ones. Dealbreaker and "complex incompatible" pairs reuse the same words with opposite sentiment
("I love X" / "I can't stand X"), so they score 0.71–0.88, while many compatible pairs mention
different activities and score low. This is the gap fine-tuning has to close.

## Fine-tuning results (iteration 2)

`CosineSimilarityLoss` on the 6,000 training pairs only: 4 epochs, batch size 16, learning rate
2e-5, no warmup (`reports/metrics_2.json`). Training loss fell every epoch (0.158 → 0.115 → 0.108 →
0.103), so no rule fired. Scores are on the 1,469 eval pairs, with 95% bootstrap intervals in brackets.

| Metric | Baseline | Fine-tuned | Change | Target |
| --- | ---: | ---: | ---: | --- |
| Margin | −0.079 | **0.574** [0.545, 0.602] | +0.653 | ≥ 0.05 ✅ |
| Effect size (Cohen's d) | −0.364 | **2.18** [2.01, 2.36] | +2.54 | ≥ 0.50 ✅ |
| False positive rate (≥ 0.5) | 0.480 | **0.229** [0.200, 0.258] | −0.251 | ≤ 0.35 ✅ |
| Cluster purity | 0.599 | **0.833** | +0.234 | ≥ 0.65 ✅ |
| AUC-ROC | 0.401 | **0.915** [0.900, 0.928] | +0.514 | — |
| Compatible mean similarity | 0.435 | 0.770 | +0.335 | — |
| Incompatible mean similarity | 0.514 | 0.196 | −0.317 | — |
| Accuracy at 0.5 | 0.405 | 0.836 | +0.431 | — |

Train scores are only a little higher than eval (AUC 0.943 vs 0.915), so there's no sign of overfitting.

**Where it still struggles.** The model has learned to compare *sentiment*. Pairs where both
people are positive score high, and pairs with opposite feelings score low. That fixes
dealbreakers (FPR 0.99 → 0.00) and complex incompatible pairs (1.00 → 0.00). It doesn't help when
both people are positive about *different* things:

- `subtle_mismatch`: compatible and incompatible pairs score almost the same (0.754 vs 0.738).
  All 121 incompatible ones are called compatible, which is **121 of the 174 remaining false positives**.
- `llm_judged_*`: only partly separated (0.62 vs 0.43). 37% of compatible ones are missed, and
  29% of incompatible ones are called compatible.

**Caveats.** The eval set is used to choose between iterations, so the final numbers are slightly
optimistic. Eight eval pairs with `pair_type = compatible` but label 0 score 0.92, which supports
the Phase 1 finding that they are probably mislabelled. The 9 eval pairs that also appear in train
(in swapped order) score about −0.05, like other incompatible pairs, so seeing them in training
didn't inflate the results.

## Choosing the number of epochs (iterations 2–4)

Each run changed only `EPOCHS`; everything else was the same (batch 16, learning rate 2e-5, no
warmup, seed 42). The training loss curves overlap exactly, so the runs are reproducible.

| | Iteration 3 | **Iteration 2** | Iteration 4 |
| --- | ---: | ---: | ---: |
| Epochs | 2 | **4** | 6 |
| Final training loss | 0.117 | 0.103 | 0.093 |
| Eval Cohen's d [95% CI] | 2.09 [1.93, 2.26] | **2.18** [2.01, 2.36] | 2.16 [1.99, 2.33] |
| Eval FPR [95% CI] | 0.267 [0.237, 0.297] | **0.229** [0.200, 0.258] | 0.213 [0.184, 0.243] |
| Eval AUC | 0.907 | **0.915** | 0.914 |
| Train d − eval d (gap) | 0.19 | **0.35** | 0.63 |
| `subtle_mismatch` FPR | 1.000 | 1.000 | 0.917 |
| Training time | 90 s | 186 s | 266 s |
| Kept? | No | **Yes** | No |

- **2 epochs undertrains.** Both eval and train scores drop, and FPR is outside iteration 2's interval.
- **6 epochs adds nothing measurable on eval.** Every difference from iteration 2 is within its
  95% intervals. Meanwhile train d keeps rising, so the gap between train and eval almost
  doubles: the model is starting to memorise the training data. (Iteration 4 does start to
  separate a few `subtle_mismatch` pairs, but not enough to change the headline metrics.)
- **4 epochs (iteration 2) is the final configuration**, and the charts use it. The decision is
  recorded in `logs/iteration_log.md` (iterations 3 and 4).

## Charts

Baseline (iteration 1) against the final fine-tuned model (iteration 2), all on the 1,469 eval
pairs. Regenerate with `python src/visualize.py`.

### Similarity distributions

![Cosine similarity distributions, baseline vs fine-tuned](reports/charts/similarity_distributions.png)

Before fine-tuning, the two labels overlap and incompatible pairs score *higher*. Afterwards,
incompatible pairs cluster near 0 and compatible pairs near 0.8–0.95. The remaining overlap above
the 0.5 threshold is mostly `subtle_mismatch` pairs.

### UMAP projections

![UMAP of eval pair embeddings, baseline vs fine-tuned](reports/charts/umap_projections.png)

Each dot is one pair: the element-wise product of its two statement embeddings, which adds up to
the pair's similarity. The baseline is one mixed cloud. After fine-tuning, the pairs form separate
groups: incompatible and dealbreaker pairs in their own groups, compatible pairs in one large group
(613 pairs, 80% compatible). The incompatible pairs inside that large group are almost all
`subtle_mismatch` pairs, which the model places among the compatible ones.

### Effect size by category

![Cohen's d per preference category, baseline vs fine-tuned](reports/charts/category_effect_sizes.png)

All four categories went from negative or near-zero d to well above the 0.50 target. Dealbreakers
improved most (d = 5.13) and values least (1.47). Dealbreakers are all incompatible, so their d is
measured against all compatible pairs.

### ROC curves

![ROC curves, baseline vs fine-tuned](reports/charts/roc_curves.png)

The baseline curve falls below the chance line (AUC 0.40: worse than guessing). The fine-tuned
curve bows toward the top-left corner (AUC 0.915).

### Training loss

![Training loss per epoch for iterations 2–4](reports/charts/training_loss.png)

Iterations 2–4 (4, 2 and 6 epochs) use the same seed, so they follow the same curve until each
one stops. The final setting, iteration 2 (dark navy, drawn on top), covers the others up to
epoch 4; iteration 4 (green) shows only past that point. Most of the drop happens in epoch 1,
and after epoch 2 the loss falls only about 5% per epoch.

### Improvement in each metric

![Change in each core metric, fine-tuned minus baseline](reports/charts/improvement_delta.png)

Every metric improved: blue bars are improvements, measured in the direction where "better" points
for that metric (lower is better for the false positive rate and the incompatible mean).

## Summary

The pre-trained `all-MiniLM-L6-v2` model scored worse than chance on dating compatibility
(AUC 0.40, Cohen's d −0.36). It rated pairs as similar when they used the same words, even with
opposite feelings ("I love smoking" / "I'd never date a smoker"). Fine-tuning with
`CosineSimilarityLoss` for 4 epochs on the 6,000 training pairs met all four targets on the eval
set: margin 0.574, Cohen's d 2.18, false positive rate 0.229 and cluster purity 0.833 (AUC 0.915).
Runs with 2 epochs (undertrained) and 6 epochs (no better on eval, with a wider gap between train
and eval) confirmed 4 epochs as the final setting. The main remaining weakness is
`subtle_mismatch`: the model has learned whether both people *feel the same way*, but not whether
two different positive interests go together. These pairs account for 121 of the 174 remaining
false positives.
