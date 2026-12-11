# Iteration Log

Every training configuration change, why it was made, and its effect on the eval metrics.
Iteration 1 is the pre-trained baseline that every later iteration is compared against.

<!-- iteration:1 -->
## Iteration Log Entry — Iteration 1: Baseline

| Field | Value |
| --- | --- |
| Change | None: pre-trained `sentence-transformers/all-MiniLM-L6-v2`, no fine-tuning |
| Reason | Reference point that every fine-tuned iteration is compared against |
| Metric Before | — |
| Metric After | Cohen's d = -0.3640, FPR = 0.4803, margin = -0.0788, AUC = 0.4008, purity = 0.5990 |
| Delta | — |
| Keep? | Yes: reference baseline |
<!-- /iteration:1 -->

<!-- iteration:2 -->
## Iteration Log Entry — Iteration 2: Fine-tuning

| Field | Value |
| --- | --- |
| Change | Fine-tuned `sentence-transformers/all-MiniLM-L6-v2` with CosineSimilarityLoss: EPOCHS=4, BATCH_SIZE=16, LEARNING_RATE=2e-05, WARMUP_RATIO=0 |
| Reason | Starting configuration from INSTRUCTIONS.md; baseline Cohen's d = -0.3640 and FPR = 0.4803 miss their targets (≥ 0.50, ≤ 0.35) |
| Metric Before | Cohen's d = -0.3640, FPR = 0.4803, margin = -0.0788, AUC = 0.4008, purity = 0.5990 (baseline (iteration 1)) |
| Metric After | Cohen's d = 2.1771, FPR = 0.2289, margin = 0.5740, AUC = 0.9148, purity = 0.8325 |
| Delta | d: +2.5411, FPR: -0.2514, margin: +0.6528, AUC: +0.5140, purity: +0.2335 |
| Keep? | Yes: best so far (Cohen's d higher than baseline (iteration 1)) |
<!-- /iteration:2 -->

<!-- iteration:3 -->
## Iteration Log Entry — Iteration 3: Fine-tuning

| Field | Value |
| --- | --- |
| Change | EPOCHS 4 → 2 (vs iteration 2) |
| Reason | Check whether 4 epochs are needed: loss fell only 5-7% per epoch after epoch 2 |
| Metric Before | Cohen's d = 2.1771, FPR = 0.2289, margin = 0.5740, AUC = 0.9148, purity = 0.8325 (iteration 2) |
| Metric After | Cohen's d = 2.0905, FPR = 0.2671, margin = 0.5688, AUC = 0.9067, purity = 0.8128 |
| Delta | d: -0.0866, FPR: +0.0382, margin: -0.0052, AUC: -0.0081, purity: -0.0197 |
| Keep? | No: Cohen's d not higher than iteration 2, and FPR 0.267 is outside iteration 2's 95% interval [0.200, 0.258]. Train scores fell too (train d 2.53 → 2.28), so 2 epochs undertrains. |
<!-- /iteration:3 -->

<!-- iteration:4 -->
## Iteration Log Entry — Iteration 4: Fine-tuning

| Field | Value |
| --- | --- |
| Change | EPOCHS 4 → 6 (vs iteration 2) |
| Reason | Check whether more than 4 epochs helps: iteration 2's loss was still falling ~5% per epoch |
| Metric Before | Cohen's d = 2.1771, FPR = 0.2289, margin = 0.5740, AUC = 0.9148, purity = 0.8325 (iteration 2) |
| Metric After | Cohen's d = 2.1583, FPR = 0.2132, margin = 0.5622, AUC = 0.9141, purity = 0.8264 |
| Delta | d: -0.0188, FPR: -0.0157, margin: -0.0118, AUC: -0.0007, purity: -0.0061 |
| Keep? | No: Cohen's d not higher than iteration 2; every eval change is within iteration 2's 95% intervals. Train d rose 2.53 → 2.79 while eval d stayed flat, so the train/eval gap almost doubled (0.35 → 0.63): early overfitting, for 43% more training time. **Final setting: EPOCHS=4 (iteration 2).** |
<!-- /iteration:4 -->
