# ClawMark Split Manifests

These files contain task IDs only (`<domain>_task<N>`, i.e. `tasks/<domain>/task<N>` in the ClawMark
checkout selected by `scenario.settings.clawmark_repo`). They are copied unchanged from the pre-V2
`autosaddler-exp` ClawMark accuracy lanes (`data/clawmark/`, commit `3498e69`).

The split is out-of-distribution by domain: each of the 13 domains belongs to exactly one split.

| File | Tasks | Purpose |
|---|---:|---|
| `train.json` | 50 | Training split: clinical_assistant, content_operation, eda, executive_assistant, hr, research_assistant |
| `val.json` | 20 | Development (ranking) split: investment_analyst, pm, real_estate |
| `test.json` | 30 | Holdout: ecommerce, insurance, journalist, legal_assistant; never opened during optimization |
| `test_stage0.json` | 22 | `test.json` without `ecommerce_task1` and `insurance_task1`–`7`, which have no stage-0 rubric and score 0 under `--max-stages 1` |
| `smoke_train.json` | 3 | Smoke subset of `train.json` (`share_accuracy_smoke_train.json`) |
| `smoke_val.json` | 3 | Smoke subset of `val.json` (`share_accuracy_smoke_val.json`) |
