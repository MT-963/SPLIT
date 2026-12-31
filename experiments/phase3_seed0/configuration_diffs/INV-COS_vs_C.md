# INV-COS against C (n5-p2-inv0.1-C-seed0)

| setting | control | new |
|---|---|---|
| `objective.inv_distance` | None | cosine |
| `objective.lambda_var` | 0.001 | None |
| `objective.preset` | C | INV |
| `run.name` | n5-p2-inv0.1 | p3-inv-cos |
| `train.select_scores` | None | autocast |

Every setting that is not listed is identical. `train.select_scores: autocast` makes checkpoint
selection use the same bf16 scores as the control did; see implementation_notes.md.
