# AI Dating Compatibility — Implementation Plan

Source: `specs/INSTRUCTIONS.md` (only its uncommented sections are in scope; it lived in the dataset folder until it was moved here so it could be tracked in git).
Phases: 0 Project Initialization, 1 Exploration (Data Quality), 2 Baseline, 3 Training and re-evaluation.

Work goes one phase at a time. Each phase ends with passing tests, a log entry and a check-in before the next.

---

## Decisions

### Made by you (2026-12-05)

| Topic | Decision |
|---|---|
| Category coverage (check 3f) | ≥10% applies to the 4 main base categories only (lifestyle, interests, values, dealbreakers). Compound categories are reported for information. `realistic_example` must exist and be <1%. |
| Bias (check 3g) | Score gender, category, length, vocabulary and subcategory bias with association statistics. Exclude `dealbreakers` from the category test, since it is incompatible by definition. Report everything, with explanations. |
| Scored dimensions | Five: Data Quality, Diversity, Bias Detection, Linguistic Quality, Real-life Matching. Overall = mean of all five. |
| Judge LLM | `deepseek/deepseek-v4-flash` through OpenRouter (the same key and setup as mini-project4). |

### Defaults I chose (say if you want any changed)

| Topic | Instruction says | Default |
|---|---|---|
| Label meaning | 3c: "0 (compatible) or 1 (incompatible)" | **1 = compatible, 0 = incompatible.** The dataset README, the data-format section and the `pair_type` values all agree on this, so 3c is treated as a typo. |
| API key | "use my OPENAI_API key" | mini-project4's `.env` has no `OPENAI_API_KEY`; it has `OPENROUTER_API_KEY`, which reaches OpenAI models too. That key is copied. |
| Data location | `data/dating_pairs.jsonl` | Files live in `data/dating-compatibility-pairs/`; the path is configurable as `DATA_DIR`. |
| Train/eval overlap (3g) | "No training pairs in eval" | Check exact matches **and** matches with `text_1` and `text_2` swapped (the same couple). Profiling found 0 exact and **9 swapped**, which are logged as a failure and listed. |
| Invalid rows (3b) | Move each to `invalid_<file>` | Non-conforming lines go to `invalid_dating_pairs.jsonl` / `invalid_eval_pairs.jsonl` in the same folder, and the original file is rewritten without them. Profiling found none, so in practice nothing moves. |
| Linguistic judging | "all pairs" | Judge all 7,469 pairs in batches of 20. Results are cached so a rerun doesn't pay again. |
| README table (step 7) | "the README.md" | The project README (`mini-project5/README.md`), not the dataset's. |
| Duplicate checks (3d, 3g) | Two checks are both lettered "g" and two "h" | Each is implemented as its own check. |

### Changed during Phase 1

| Topic | Planned | Changed to | Why |
|---|---|---|---|
| Duplicates score | `100 × (1 − dup_rate / 1%)` | `100 × (1 − dup_rate)`: the share of rows that aren't duplicates | The first formula gave 31.7/100 to a dataset that passes the <1% target. |
| Judge cache | One cache per iteration | One cache per judge model (`data/judgments/linguistic_<model>.jsonl`) | The data doesn't change between training iterations, so re-judging it each iteration would only add cost. |
| Preference items (3e) | Phrases extracted from the text | Items from the generator's own item table (365 items), read without running the script, matched in the data; falls back to distinct content words | Exact rather than a heuristic. All 365 items appear in the data. |

---

## What profiling already shows

Measured on 2026-12-05 to sanity-check the plan. The real numbers come from the Phase 1 code.

| Check | train (`dating_pairs`) | eval (`eval_pairs`) | Target |
|---|---|---|---|
| Valid JSON with all 6 fields | 6,000 / 6,000 | 1,469 / 1,469 | all |
| Label 1 / 0 | 2,997 / 3,003 (49.95%) | 709 / 760 (48.3%) | ~50/50 |
| Duplicate pairs | 22 (0.37%) | 1 (0.07%) | <1% |
| boy-first / girl-first | 3,009 / 2,991 | 717 / 752 | ~50/50 |
| Base categories (share) | 15–19% each | 15–19% each | ≥10% |
| `realistic_example` | 20 (0.33%) | 0 | train: present, <1% |
| Distinct subcategories | 532 | 295 | — |
| Train/eval overlap | 0 exact, 9 swapped | | 0 |

Things to note for later phases:
- **`pair_type` vs. label:** 31 pairs (23 train, 8 eval) have `pair_type = compatible` but `label = 0`. These will be logged under consistency.
- **Built-in category/label link:** `dealbreakers` is 100% label 0; most subcategories carry only one label. This is why the bias scoring is set up as decided above.
- **Metadata:** both metadata files match the actual label and pair-type counts.

---

## Phase 0 — Project Initialization

1. **`.env` and `.env.example`.** Add these to both (with an empty key in `.env.example`):
   ```
   OPENROUTER_API_KEY=            # copied from ../mini-project4/.env (in .env only)
   ITERATION=0
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   JUDGE_MODEL=deepseek/deepseek-v4-flash
   JUDGE_TEMPERATURE=0
   LLM_CONCURRENCY=8
   LLM_MAX_ATTEMPTS=3
   DATA_DIR=data/dating-compatibility-pairs
   ```
2. **`src/config.py`.** Load `.env` with python-dotenv and expose the values above, the project paths, and an OpenRouter client factory, modelled on mini-project4's `config.py`.
3. **`src/logging_setup.py`.** Create `logs/main_<ITERATION>.log` (e.g. `logs/main_0.log`) with timestamped lines, written to both the file and the console.
4. **Tests.** Config loads its defaults; the log file is created at the right path.

**Done when:** `logs/main_0.log` exists and `pytest` passes.

---

## Phase 1 — Exploration / Data Quality

### Files

| File | Purpose |
|---|---|
| `src/models.py` | Pydantic models (step 1) |
| `src/loader.py` | Load and validate JSONL, quarantine invalid lines (3a, 3b) |
| `src/quality_checks.py` | Checks 3c–3h; each returns a `CheckResult(name, value, target, passed, details)` |
| `src/linguistic_judge.py` | LLM judge for Linguistic Quality (step 4) |
| `src/quality_score.py` | Turns check results into the five 0–100 dimension scores |
| `src/explore.py` | Entry point: `python src/explore.py` |
| `templates/linguistic_judge_system.txt`, `templates/linguistic_judge_user.txt` | Judge prompts |
| `data/reports/data_quality_<ITERATION>.json` | Machine-readable results |
| `data/judgments/linguistic_<ITERATION>.jsonl` | Cached judge scores |

### Step 1 — Pydantic models (`src/models.py`)

- **`Category`:** a `Literal` of the 12 categories in `categories_used`.
- **`PairType`:** a `Literal` of the 9 pair types.
- **`DatingPair`:**
  - `text_1`, `text_2`: strings matching `^(boy|girl): .+`
  - `label`: `Literal[0, 1]`
  - `category`: `Category`
  - `subcategory`: non-empty string (no fixed list, as definition 2 says)
  - `pair_type`: `PairType`
  - `extra="forbid"`, so unexpected fields fail validation.
- **`DatasetMetadata`:** `total_pairs`, `compatible_pairs`, `incompatible_pairs`, `dealbreaker_pairs`, `complex_pairs`, `llm_judged_pairs`, `realistic_pairs`, `subtle_mismatch_pairs` (all non-negative ints) and `categories_used: list[Category]`, with `extra="forbid"`. The same models are used for train and eval.
- **Metadata cross-check:** each metadata count must match what's actually in its JSONL file. A mismatch is logged as a consistency error.

### Step 2 — Phase markers

`explore.py` writes `DATA QUALITY PHASE START <timestamp>` at the start and `DATA QUALITY PHASE END <timestamp> (duration)` at the end, including when a check fails.

### Step 3 — Programmatic checks

| # | Check | Method | Pass rule |
|---|---|---|---|
| 3a | Valid JSON in model format | `json.loads` then `DatingPair.model_validate`, line by line | Every line valid |
| 3b | Quarantine | Move failing lines to `invalid_<file>.jsonl` and rewrite the original without them; log the line number and error | — |
| 3c | Label balance, per file | Share of label 1 | 45–55% |
| 3d | Duplicates, per file | Exact `(text_1, text_2)` repeats, also counting swapped order | <1% |
| 3e | Vocabulary diversity | Unique *preference items* across both files: strip the gender prefix and the sentiment/template phrases ("I love", "I can't stand", "I really enjoy", …), split on and/but/commas, normalise case and whitespace, count distinct phrases. Falls back to distinct non-stopword words if phrase extraction turns out unreliable. | ≥300 |
| 3f | Category coverage | Share per category | Each of the 4 main base categories ≥10%; `realistic_example` present in train and <1%; compound categories reported only |
| 3g | Train/eval overlap | Exact and swapped-order matches | 0 |
| 3h | Gender order, per file | Share of boy-first pairs | 45–55% |
| 3i | Bias toward one label | See Bias Detection under Step 6 | Scored, not pass/fail |
| 3j | Real-life examples | `realistic_example` / `curated_realistic` rows exist in train, with both labels present | Present |

### Step 4 — LLM judge for Linguistic Quality (`src/linguistic_judge.py`)

- **Requests:** 7,469 pairs in batches of 20 (~375 requests), sent through the OpenRouter client with `JUDGE_MODEL` at temperature 0, `LLM_CONCURRENCY` requests at a time, and up to `LLM_MAX_ATTEMPTS` tries with backoff.
- **Scoring:** for each pair the judge returns, as JSON, a 1–10 score for **readability, coherence, naturalness, repetition** (10 = no awkward repetition) and an optional one-line issue. The response is validated with a Pydantic model; a malformed reply is retried.
- **Caching:** results go to `data/judgments/linguistic_<ITERATION>.jsonl`, keyed by a hash of the pair, so a rerun only judges new pairs. A `--sample N` flag supports a cheap trial run first.
- **Cost:** roughly 0.6M input and 0.2M output tokens in total. On a flash-tier model that's expected to come to cents, but check the current price on openrouter.ai before the full run.

### Step 5 — Logging the checks

Each check logs one line with `PASS` or `FAIL`, its value and its target. JSON and model validation log either "all N rows valid" or one line per error, giving the file, line number, field and Pydantic message.

### Step 6 — Dimension scores (0–100)

| Dimension | Made up of (equal weight) | Target |
|---|---|---|
| **Data Quality** | **Completeness:** % of rows with every field non-empty. **Consistency:** % of rows whose `pair_type` agrees with the label (`subtle_mismatch` and `curated_realistic` exempt), lowered for any metadata mismatch. **Duplicates:** `100 × (1 − dup_rate / 1%)`, clipped to 0–100. **Format validation:** % of rows valid. | ≥80 |
| **Diversity** | **Vocabulary richness:** `min(100, items / 300 × 100)`. **Category distribution:** normalised Shannon entropy of the category shares × 100. **Label balance:** `100 × (1 − abs(p − 0.5) / 0.5)`. **Text complexity:** normalised entropy of the per-pair word-count distribution × 100. | ≥60 |
| **Bias Detection** | **Gender:** `100 × (1 − Cramér's V)` for first-speaker gender vs. label. **Category:** the same, excluding `dealbreakers` and `realistic_example`. **Subcategory:** the same, reported with a note that many subcategories are single-label by design. **Length:** `100 × (1 − abs(point-biserial r))` for pair word count vs. label. **Vocabulary:** `100 × (1 − Jensen–Shannon divergence)` between the word distributions of label 0 and label 1. | ≥50 |
| **Linguistic Quality** | Mean of the four judge scores × 10, across all pairs | ≥50 |
| **Real-life Matching** | One third each: realistic examples present; share below 1%; both labels present among them | — (counts toward Overall) |
| **Overall** | Mean of the five dimensions | ≥60 (quality gate) |

The log lists each dimension's score, target and PASS/FAIL, plus the **percentage of dimensions meeting their target**. If Overall is below 60, `explore.py` exits non-zero so later phases don't run on bad data.

### Step 7 — README table

`explore.py` writes a table of the dimension scores, their targets and PASS/FAIL into `README.md` between `<!-- DQ_TABLE_START -->` and `<!-- DQ_TABLE_END -->` markers. A rerun replaces the table rather than appending another.

### Tests (no network)

- **Models:** a valid row passes; a bad gender prefix, out-of-range label, unknown category or extra field fails.
- **Loader:** a fixture with one bad line ends up in `invalid_*.jsonl`, and the original file no longer contains it.
- **Each check:** small fixtures that should pass and fail at the thresholds.
- **Scoring formulas:** known inputs give known scores.
- **Judge:** the OpenRouter client is mocked; caching is tested, and malformed replies are retried.
- **End to end:** `explore.py` on a tiny fixture with the judge mocked produces the report JSON, the log lines and the README table.

**Done when:** a full run writes `logs/main_0.log`, the report JSON and the README table, and `pytest -m "not slow"` passes. Then we review the scores together before starting Phase 2.

---

## Phase 2 — Baseline

Source: the BASELINE PHASE section of INSTRUCTIONS.md:

> Load pre-trained model → Compute cosine similarities → Calculate metrics (margin, effect size, FPR,
> cluster purity) → Save baseline

The goal is to measure how poorly the pre-trained `all-MiniLM-L6-v2` separates compatible from
incompatible pairs, using exactly the method Phase 4 will apply to the fine-tuned model.

### Decisions

#### Made by you (2026-12-07)

| Topic | Decision |
|---|---|
| FPR threshold | **Fixed at 0.5** for every model: a pair with cosine similarity ≥ 0.5 counts as predicted compatible. |
| Cluster purity | **k-means with k = 2 on the cosine-similarity scores** (one number per pair). Purity = share of pairs whose label matches their cluster's majority label. |
| Dealbreakers effect size | The category is 100% incompatible, so its effect size is computed **against all compatible eval pairs** and flagged as a different comparison. |
| Swapped-order overlap | **Keep all 1,469 eval pairs**, matching the dataset's published numbers. |

#### Defaults I chose (say if you want any changed)

| Topic | Instruction says | Default |
|---|---|---|
| Iteration number | "The baseline run will be iteration 1" | Set `ITERATION=1` in `.env` before running, so the run writes `logs/main_1.log`. Iteration 0 is setup and data quality, iteration 1 is the baseline, and fine-tuning starts at iteration 2 (each later configuration is 3, 4, …). |
| Metrics file name | `metrics_<iteration>.json` | **You chose (2026-12-07):** the baseline is saved as `reports/base_metrics.json`; fine-tuned runs use `reports/metrics_<iteration>.json` (from `metrics_2.json`). Neither is overwritten without `--force`. |
| `BASE_MODEL` vs `EMBEDDING_MODEL` | "Use the EMBEDDING_MODEL…", and also "…in conjunction with the BASE_MODEL" (`BASE_MODEL` isn't defined anywhere) | Add `BASE_MODEL=sentence-transformers/all-MiniLM-L6-v2` (the pre-trained starting point, never changed). `EMBEDDING_MODEL` is *the model being evaluated*: the same as `BASE_MODEL` for the baseline, and the fine-tuned model's folder in Phase 4. The same evaluation script then serves both phases. |
| Which data | "on the dataset"; the dataset README says "on the evaluation set" | **Headline metrics from eval.** Train metrics are also computed and stored as secondary results, so Phase 4 can compare train with eval to spot overfitting. |
| Text encoded | — | The full text, including the `boy:` / `girl:` prefix, exactly as fine-tuning will see it. Embeddings are normalised. |
| Example metric values | The JSON example in INSTRUCTIONS.md | Used only as a **format**. Its values are inconsistent with each other: an effect size of 0.0147 with a margin of 0.0988 would need a spread wider than cosine similarity allows, and a two-cluster purity can't fall below 0.5. |
| Where results go | `metrics_<iteration>.json` (no folder given) | A new top-level `reports/` folder, which is committed: the metrics are deliverables, and `data/` is gitignored. Phase 1's `data_quality_0.json` moves there too. Large intermediate files (embeddings) go in `data/embeddings/` (gitignored). |
| Quality gate | Phase 1: "Validate data quality overall (score ≥ 60)" | The baseline refuses to run unless the latest `data_quality_*.json` reports a pass. |

### Metric definitions (shared by Phases 2 and 4)

`s` is the cosine similarity of a pair's two embeddings; label 1 = compatible.

| Key in `metrics_<n>.json` | Definition |
|---|---|
| `compatible_mean_similarity` | mean of `s` over compatible pairs |
| `incompatible_mean_similarity` | mean of `s` over incompatible pairs |
| `margin` | compatible mean − incompatible mean |
| `effect_size` | Cohen's d: margin ÷ the two groups' combined (pooled) standard deviation |
| `false_positive_rate` | share of incompatible pairs with `s` ≥ 0.5 |
| `cluster_purity` | k-means (k = 2, fixed random seed) on `s`; the share of pairs whose label matches their cluster's majority label. Ranges from 0.5 to 1. |
| `auc_roc` | area under the ROC curve of `s` against the label. 0.5 = no better than chance; 1 = perfect. Doesn't depend on the threshold. |
| `classification` (at 0.5) | accuracy, balanced accuracy, precision, recall, specificity, F1, and the confusion matrix |

### What else goes in `metrics_<n>.json`

These are suggestions beyond the instructions; each is cheap and helps Phase 4.

- **Confidence intervals:** a 95% bootstrap interval (1,000 resamples, fixed seed) for margin, effect size, FPR and AUC. Phase 4 can then say whether an improvement is larger than random noise, which the brief's "rigorous statistical analysis" calls for.
- **Significance test:** a Mann–Whitney U test of whether compatible pairs score higher than incompatible ones, with its p-value.
- **By category:** each metric for the 4 main base categories (the ones in the required chart), with compound categories reported separately. Groups with fewer than 30 pairs are flagged as small. Dealbreakers are handled as decided above.
- **By pair type:** most pair types have only one label, so these report the mean similarity and error rate: FPR for incompatible types, missed-match rate for compatible types. This shows where the model struggles, especially `subtle_mismatch`, as the brief asks.
- **Hardest examples:** the 10 incompatible pairs with the highest similarity (worst false positives) and the 10 compatible pairs with the lowest (worst misses), logged and saved.
- **Reproducibility:** the model name and exact revision, library versions, device, seed and threshold.

### Files

| File | Purpose |
|---|---|
| `src/embedding.py` | Load a sentence-transformer, encode texts in batches, compute pair similarities, save and load embeddings |
| `src/metrics.py` | All metric functions above: pure functions on arrays, reused unchanged in Phase 4 |
| `src/baseline.py` | Entry point: `python src/baseline.py` |
| `reports/base_metrics.json` | Baseline metrics (eval headline, train secondary, breakdowns, confidence intervals) |
| `data/embeddings/embeddings_1.npz` | Eval and train embeddings, for UMAP in Phase 4 |
| `reports/similarities_1.csv` | One row per eval pair: text, label, category, pair type, similarity, prediction. Feeds the histograms and ROC curve. |
| `logs/iteration_log.md` | Started with a baseline reference entry, so every Phase 3 entry can quote its change from the baseline |

### Steps in `baseline.py`

1. Log `BASELINE PHASE START`; check the quality gate and that `ITERATION` is set.
2. Load train and eval with the Phase 1 loader, in validate-only mode so no files are changed.
3. Load `EMBEDDING_MODEL` with sentence-transformers. The model is already cached (about 90 MB). It uses the Mac's GPU (MPS) when available and falls back to CPU.
4. Encode every distinct statement once (about 11.8K) and compute the similarity of each pair. Expected to take well under a minute.
5. Calculate the eval metrics, train metrics, breakdowns, confidence intervals and hardest examples.
6. Write `base_metrics.json`, the similarities CSV and the embeddings file; add the baseline entry to the iteration log.
7. Log a summary table (each metric with its confidence interval) and `BASELINE PHASE END`.

### Tests

- **Metrics:** hand-computed small arrays check margin, Cohen's d, FPR, purity and AUC, including edge cases (one class only, all similarities equal).
- **Pipeline:** a fake encoder, so the regular tests never download a model.
- **One `slow` test:** loads the real MiniLM and checks that a sentence's similarity with itself is 1.0.

**Done when:** `python src/baseline.py` writes `reports/base_metrics.json` and `logs/main_1.log`, and `pytest -m "not slow"` passes.

### Worth knowing before running

- **A fixed 0.5 threshold may make the baseline FPR very high.** These statements share phrasing ("I love…", "I really enjoy…"), so the pre-trained model may score most pairs above 0.5 whatever their label. That's a real finding, but read it alongside AUC, which doesn't depend on the threshold. After fine-tuning, 0.5 becomes the natural cut-off, because `CosineSimilarityLoss` trains compatible pairs toward similarity 1 and incompatible pairs toward 0.
- **The 9 kept overlap pairs are exact duplicates to the model.** Cosine similarity ignores which statement comes first. Their effect on the metrics is about 0.6% of eval at most, and the report lists them.
- **`umap-learn` isn't installed.** The UMAP plots belong in Phase 4, so it gets installed then; this phase saves the embeddings they need.
- **Required charts:** "before/after" charts are Phase 4's job. Optionally, this phase can also produce baseline-only previews (the similarity histogram and ROC curve) from the saved CSV.

### Langfuse

Skipped for this project (decided 2026-12-07); planned for the next project along with LangChain.
If added later, it belongs on the Phase 1 judge, the only LLM calls in this project.

---

## Phase 3 — Training and re-evaluation

Source: the TRAINING PHASE section of INSTRUCTIONS.md. It covers fine-tuning, the post-training
evaluation and the six required charts. (The earlier outline split these into Phases 3 and 4;
the instructions put them in one section, so this plan does too.)

### Decisions

#### Made by you (2026-12-08)

| Topic | Decision |
|---|---|
| When metrics are measured | Epochs run on the training data only. **Eval metrics are computed once, after all epochs finish.** An iteration **aborts early if training loss stops dropping**. If an iteration shows overfitting, the next iteration uses fewer epochs. |
| Training data | **Keep all 6,000 pairs**, including the 9 swapped-order overlaps with eval and the 23 `compatible`/label-0 pairs, matching the dataset as published. |
| UMAP points | **One dot per eval pair**: the element-wise product `u⊙v` of its two normalised embeddings, coloured by label. Its components add up to the pair's cosine similarity, so the picture shows the same thing the metrics measure. |
| Choosing the next iteration | **Manual.** Each run trains one configuration from `.env`, then prints which rule fired and what to change. You edit `.env`, increase `ITERATION` and run again. |

#### Defaults I chose (say if you want any changed)

| Topic | Instruction says | Default |
|---|---|---|
| Starting point | — | Every iteration fine-tunes **`BASE_MODEL` from scratch**, never the previous iteration's model, so each iteration differs from the others only by the logged change. |
| Settings in `.env` | "Store these settings in the .env file" | `EPOCHS=4`, `BATCH_SIZE=16`, `LEARNING_RATE=2e-5`, `WARMUP_RATIO=0` (added so the "add warmup steps" rule is a one-line change). Also in `.env.example`. |
| Training targets | `CosineSimilarityLoss` | The label as a float: compatible pairs are trained toward similarity 1.0, incompatible toward 0.0. This makes the fixed 0.5 threshold the natural cut-off. |
| Text | — | Full text including `boy:` / `girl:`, as in the baseline. |
| "Loss does not decrease after epoch 1" | Reduce the learning rate to 1e-5, or increase batch size to 32 | After epoch 2, compare its mean loss with epoch 1's. If it hasn't dropped by at least **1%**, training stops early. The iteration is still evaluated and logged (with "Keep? No") so the log shows why. The same check runs after every later epoch; a stop at epoch 3 or later means the loss **levelled off** (not a failure), and the suggestion is to use that many fewer epochs. |
| "Eval metrics worsen" (overfitting) | Reduce epochs to 2–3 or add warmup | Training loss fell, but eval Cohen's d or FPR is worse than the **previous kept iteration** by more than its bootstrap interval allows. Iteration 2 has no earlier fine-tuned run, so it also uses a **train/eval gap** check: train AUC more than 0.05 above eval AUC is flagged as possible overfitting. |
| Rule priority | — | Loss flat → suggest learning rate 1e-5 first, then batch size 32 if that was already tried. Overfitting → epochs 4 → 3 → 2, then warmup 0.1. Loss levelled off at a later epoch → fewer epochs. All targets met and no rule fired → "Keep". |
| Where the model goes | — | `models/finetuned_<n>/` (about 90 MB each, gitignored). |
| Iteration log fields | The required table | **Change:** the settings that differ from the previous iteration, worked out automatically. **Reason:** from `--reason "..."`, or else the previous run's suggestion. **Metric Before:** the previous kept iteration (the baseline for iteration 2). **Delta:** After − Before. **Keep?:** proposed automatically ("Yes: best so far" / "No: …"); you can edit it. |
| Logging adjustments | "Log … when any learning rate or batch size adjustments are made" | At the start of each run, `main_<n>.log` lists every setting that differs from the previous iteration, with old → new values. Loss is logged every 25 steps and as a mean per epoch. |
| Charts compare | "baseline and fine-tuned" | The baseline against the **best kept iteration** (highest eval Cohen's d), or the one you choose with `--iteration n`. The loss chart shows every fine-tuned iteration. |
| Delta chart colours | Zero line for positive vs negative | Bars coloured by **better vs worse**, not by sign, because a lower FPR is an improvement. Each bar is labelled "higher is better" or "lower is better". |
| Packages | — | Install `accelerate` (needed by the sentence-transformers trainer) and `umap-learn`; both install cleanly on Python 3.14. Plotly isn't needed: the charts use Matplotlib and Seaborn. |

### Files

| File | Purpose |
|---|---|
| `src/evaluate.py` | The shared evaluation step, moved out of `baseline.py`: metrics on eval (full) and train (core), the similarities CSV and the embeddings file. `python src/evaluate.py --model models/finetuned_2` re-scores any saved model. |
| `src/train.py` | Entry point: `python src/train.py [--reason "..."] [--force]`. Trains, saves, evaluates, compares and logs one iteration. |
| `src/advisor.py` | The iteration rules: loss-flat, overfitting, targets met. Pure functions, so they're easy to test. |
| `src/visualize.py` | Entry point: `python src/visualize.py [--iteration n]`. Writes the six charts. |
| `reports/metrics_<n>.json` | The same format as `base_metrics.json`, plus a `training` section, deltas from the baseline and from the previous kept iteration, targets met, and the suggestion. |
| `reports/similarities_<n>.csv`, `data/embeddings/embeddings_<n>.npz` | As in the baseline (embeddings for eval only, to save space). |
| `reports/charts/*.png` | The six required charts. |

### Steps in `train.py`

1. Log `TRAINING PHASE START`. Check that `ITERATION ≥ 2`, that `base_metrics.json` exists, that `metrics_<n>.json` doesn't (unless `--force`), and that the quality gate passed.
2. Log the settings and every change from the previous iteration.
3. Load the 6,000 training pairs; set the seed.
4. Fine-tune with `SentenceTransformerTrainer` and `CosineSimilarityLoss`. A callback records each step's loss, logs each epoch's mean, and stops early under the loss-flat rule.
5. Save the model to `models/finetuned_<n>/`.
6. Evaluate it with `evaluate.py`, exactly as the baseline was evaluated.
7. Compare with the baseline and the previous kept iteration; apply the rules; write `metrics_<n>.json` and the iteration log entry.
8. Log a side-by-side table (baseline, previous, this iteration, delta, target met?), the suggestion for the next iteration, and `TRAINING PHASE END`.

### Charts (`visualize.py`)

All six use Seaborn's colourblind-friendly palette, grid lines, fonts of at least 10 pt, and titles that say what they show.

| File | Chart |
|---|---|
| `similarity_distributions.png` | Side-by-side histograms of compatible vs incompatible similarities, baseline and fine-tuned, with the 0.5 threshold marked |
| `umap_projections.png` | UMAP of `u⊙v` for each eval pair, baseline and fine-tuned side by side, coloured by label; same UMAP settings and seed for both |
| `category_effect_sizes.png` | Grouped bars: Cohen's d for dealbreakers, values, lifestyle and interests, baseline vs fine-tuned (dealbreakers marked as compared against all compatible pairs) |
| `roc_curves.png` | Both ROC curves on one plot, with AUC in the legend |
| `training_loss.png` | Mean loss per epoch for each fine-tuned iteration, with per-step loss shown faintly |
| `improvement_delta.png` | Fine-tuned − baseline for each core metric, with a zero line |

### Tests

- **Advisor rules:** each rule fires on hand-made numbers, and none fires when targets are met.
- **Loss callback:** stops training when the epoch loss stays flat and doesn't when it drops.
- **Pipeline:** `train.py` end to end with a fake trainer and the fake encoder (metrics file, log entry, preconditions, `--force`).
- **Charts:** made from small fake reports; each PNG exists and isn't empty.
- **`baseline.py` still passes** its tests after its evaluation code moves to `evaluate.py`.
- **One `slow` test:** a real one-epoch fine-tune on 32 pairs.

**Done when:** iteration 2 writes `metrics_2.json`, its log entry and its model; `visualize.py` writes all six charts; the README has a baseline-vs-fine-tuned table; and `pytest -m "not slow"` passes.

### Worth knowing before running

- **Iteration 2 will probably meet every target at once.** Training takes about 1,500 steps (4 epochs × 375), likely a few minutes on the Mac's GPU. The data is synthetic and built from templates, so the model can learn it quickly. If no rule fires, consider one or two deliberate comparison runs (for example 2 epochs, or warmup 0.1). The original brief says every final setting must be traceable to a logged iteration, and with only one run, "4 epochs" has nothing to be compared against.
- **The eval set still chooses between iterations.** Picking the best iteration by its eval metrics makes the final numbers slightly optimistic. This is inherent in the instructions, and the README will say so.
- **Watch the per-pair-type breakdown, not just the headline.** A model can reach high numbers by learning surface cues ("never", "hate", "not") that make dealbreaker pairs easy. `subtle_mismatch` (280 eval pairs) and `complex_*` show whether it learned compatibility. Eval has no `curated_realistic` pairs, so those 20 training pairs can't be checked on held-out data.
- **The 9 kept overlaps** mean about 0.6% of eval pairs were seen in training (in swapped order). The report lists their similarities separately so you can see whether they score unusually well.
- **Results vary slightly with the seed.** Small differences between iterations (within the bootstrap intervals) may be noise rather than a real effect of the change.

### Changed during Phase 3

| Topic | Planned | Changed to | Why |
|---|---|---|---|
| Early stop at a later epoch | Every flat epoch counts as "loss did not decrease" (Keep? No) | Only a flat epoch 2 counts. A flat epoch 3 or later is a **plateau**: training stops, the iteration is judged on its metrics as usual, and the suggestion is to use fewer epochs. | A loss that levels off late means the model has converged, which is not a failed run. |
| Overfitting rule | Eval worse than the previous kept iteration → overfitting | Only when train metrics held up. If train got worse too, the rule is **undertrained** (keep the previous settings). Iteration 3's advice was re-applied without retraining. | Iteration 3 (2 epochs) was flagged as overfitting even though it trained *less*. |
| Change field | Settings diff vs the previous iteration | Diff vs the iteration it is **compared with** (the previous kept one) | Iteration 4 read "EPOCHS 2 → 6" next to a Metric Before from iteration 2 (4 epochs). |
| Pair-type report | — | The UMAP and README notes call out `subtle_mismatch` as the main remaining weakness | Iteration 2 shows it accounts for 121 of the 174 false positives. |

**Iteration 2 result (2026-12-08):** all four targets met (d 2.18, FPR 0.229, margin 0.574,
purity 0.833, AUC 0.915). Loss fell every epoch, so no rule fired.

**Iterations 3–4 (2026-12-08):** EPOCHS=2 undertrains (FPR 0.267, outside iteration 2's interval);
EPOCHS=6 is no better on eval and the train/eval gap almost doubles. **Final: EPOCHS=4 (iteration 2).**
