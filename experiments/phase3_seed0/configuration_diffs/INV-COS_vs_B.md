# INV-COS against B (n5-p2-B-seed0)

| setting | control | new |
|---|---|---|
| `objective.inv_distance` | None | cosine |
| `objective.lambda_inv` | None | 0.1 |
| `objective.preset` | B | INV |
| `run.name` | n5-p2 | p3-inv-cos |
| `train.select_scores` | None | autocast |

Every setting that is not listed is identical. `train.select_scores: autocast` makes checkpoint
selection use the same bf16 scores as the control did; see implementation_notes.md.
