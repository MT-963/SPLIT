# INV-FAKE against B (n5-p2-B-seed0)

| setting | control | new |
|---|---|---|
| `objective.inv_distance` | None | mse |
| `objective.inv_weight_bonafide` | None | 0.25 |
| `objective.inv_weight_spoof` | None | 0.75 |
| `objective.lambda_inv` | None | 0.1 |
| `objective.preset` | B | INV |
| `run.name` | n5-p2 | p3-inv-fake |
| `train.select_scores` | None | autocast |

Every setting that is not listed is identical. `train.select_scores: autocast` makes checkpoint
selection use the same bf16 scores as the control did; see implementation_notes.md.
