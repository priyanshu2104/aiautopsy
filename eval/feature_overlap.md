### Feature-overlap check (no LLM judge)

Share of labeled cases where the AI's root cause names at least one of the same dataset columns as my label.

| Group | Cases | Overlap | Rate (95% CI) |
|---|---|---|---|
| **All** | 35 | 34 | **97%** (86%–100%) |
| dev | 20 | 20 | 100% (84%–100%) |
| heldout | 15 | 14 | 93% (70%–99%) |

### Judge vs. feature overlap

| | Overlap: yes | Overlap: no |
|---|---|---|
| **Judge: MATCH/PARTIAL** | 20 | 0 |
| **Judge: NO_MATCH** | 14 | 1 |
