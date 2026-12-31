# SPLIT-GRL against E (n5-p2-tap3nv0.1-E-seed0)

| setting | control | new |
|---|---|---|
| `model.heads.adv_hidden` | None | 64 |
| `objective.grl_alpha_max` | None | 0.1 |
| `objective.grl_steepness` | None | 10.0 |
| `objective.lambda_adv` | None | 1.0 |
| `objective.preset` | E | E-ADV |
| `run.name` | n5-p2-tap3nv0.1 | p3-split-grl |
| `train.select_scores` | None | autocast |

Every setting that is not listed is identical. `train.select_scores: autocast` makes checkpoint
selection use the same bf16 scores as the control did; see implementation_notes.md.
