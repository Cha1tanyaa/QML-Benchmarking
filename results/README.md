# Results Folder

- `extension/phase1`, `extension/phase2`, `extension/phase3`: extension experiment outputs.
- `paper/original_study`: original paper benchmark outputs.

Use `docs/results.md` for workflow-level result conventions.

## Reruns

The XGBoost results on the synthetic datasets were rerun in December 2026, after `XGBoost.predict` was fixed to return the original labels. They ran on a different machine, so their training and inference times can't be compared with the other models.

`bars_and_stripes_width32` keeps its original XGBoost hyperparameters. The search was not repeated because they already reach 100% test accuracy with every seed. The old search log was removed because its accuracies were wrong.
