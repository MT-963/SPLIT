# Phase 4: final analysis

Seven new variants, seed 0, 6000 updates each, trained 2027-01-01 12:07 to 2027-01-02 06:49 UTC, evaluated by 09:46 UTC. No failure, no skipped
update. Rules: `protocol.md`. Numbers: `tables.md`, `bootstrap_results.csv`. Unless stated: policy B (`last.pt`, update 6000), held-out family F5
(generated white and pink noise). Brackets: 95 % paired speaker interval. **One training seed: a screening, not a confirmation.**

## Outcome
**No variant passes the candidate rule, and the specific idea of D3 is not supported.**

| Model | F5 DCF-T1 | F5 EER % | FRR-T1 % | SAR-T1 % | minDCF | Transfer gap | Reference EER % |
|---|---|---|---|---|---|---|---|
| B | 0.721 | 19.61 | 31.03 | 13.16 | 0.472 | 0.249 | 4.67 |
| INV-COS (archived, main comparison) | 0.463 | 16.76 | 14.73 | 18.30 | 0.411 | 0.052 | 5.14 |
| H1-PRED-KL | 1.248 | 19.31 | 64.87 | 1.57 | 0.452 | 0.796 | 3.06 |
| H2-HAN-ADAPTED | 1.054 | 20.13 | 52.65 | 5.35 | 0.476 | 0.578 | 3.80 |
| D1-DIRECTIONAL | 0.440 | 23.10 | 6.18 | 32.28 | 0.431 | 0.009 | 10.39 |
| D2-FIXED-MARGIN | 1.658 | 18.81 | 86.75 | 0.94 | 0.455 | 1.202 | 3.72 |
| D3-ADAPTIVE-DAC | 0.505 | 18.30 | 16.33 | 19.45 | 0.401 | 0.104 | 5.66 |
| D4-COS-DAC | 1.312 | 19.66 | 67.34 | 3.25 | 0.471 | 0.841 | 6.37 |
| D5-SHUFFLED-DAC | 0.460 | 16.94 | 13.80 | 19.76 | 0.425 | 0.035 | 3.47 |

| Variant | DCF-T1 minus INV-COS | DCF-T1 minus B | SAR limit (+5) | Reference limit (+1) | Rule |
|---|---|---|---|---|---|
| H1 | +0.785 | +0.527 | yes | yes | fails |
| H2 | +0.591 | +0.333 | yes | yes | fails |
| D1 | -0.023 (-0.051 to +0.003) | -0.281 | **no**, +13.99 | **no**, +5.25 | fails |
| D2 | +1.195 | +0.936 | yes | yes | fails |
| D3 | +0.042 (+0.013 to +0.071) | -0.216 (-0.250 to -0.183) | yes | yes | fails |
| D4 | +0.849 | +0.591 | yes | **no**, +1.22 | fails |
| D5 (control) | -0.003 (-0.029 to +0.022) | -0.261 (-0.292 to -0.232) | yes | yes | fails: a tie with INV-COS |

## The twenty questions
1. **Symmetric prediction consistency against augmentation only?** Not at the transferred threshold: H1 0.527 worse than B (+0.500 to +0.556). EER equal
   (-0.30 points, interval includes 0). Reference EER better, 3.06 against 4.67.
2. **Does Han-Adapted improve threshold transfer?** No. Gap 0.578 against 0.249 for B. It is better than H1 (DCF-T1 -0.194). This concerns our adaptation
   on our data, not the published method.
3. **Directional better than symmetric?** In cost yes (-0.808 against H1), but by accepting 32 % of spoofs, with the worst EERs and unbounded logits. Not a useful win.
4. **Margin beyond direction?** D3 has better EER (-4.8 points), reference EER and SAR than D1, but a higher DCF-T1 (+0.064, +0.038 to +0.092). By the
   declared endpoint the claim is not made. What the cap clearly gives is stability: logits near 11 instead of 2950.
5. **D3 better than D2?** Yes by the endpoint: -1.153 (-1.184 to -1.120), also under policy A. But EER is equal (-0.51, includes 0) and almost all of the
   difference is the transfer gap. D2 had a far stronger term early and the same target later. It cannot be credited to the adaptive target.
6. **D3 better than D5?** No. **D5, the falsification control, is better**: D3 is +0.045 worse (+0.019 to +0.071), +0.167 worse under policy A, and worse in EER.
7. **Are the recording's own margins informative?** No evidence. The control with exchanged targets did at least as well.
8. **Does saturation make D3 nearly D2?** Yes, after the start. Logged originals at or above the cap in D3: 0 % before update 300, 43 to 51 % at 300 to 600,
   89 to 93 % at 600 to 1000, 99.4 % and more from 2000. In D5 the exchange changed 62 to 87 % of the targets before update 600 and about 1 % after 2000.
9. **Does DAC add to INV-COS?** No. D4 is 0.849 worse (+0.809 to +0.891), and no better in EER under either policy.
10. **Fewer harmful flips in both classes?** No. Bona fide / spoof at T1: D3 16.0 / 15.9 %, D5 13.7 / 16.2 %, INV-COS 14.3 / 15.7 %, B 30.4 / 10.6 %. Against B, bona fide
    improve and spoof get worse. Against INV-COS, D3 gains in neither.
11. **Is a lower FRR paid with a higher SAR?** Yes, almost always. Rank correlation of FRR-T1 and SAR-T1 over the 15 models is -0.95.
12. **Discrimination or threshold?** Mostly threshold. DCF-T1 follows the transfer gap (rank correlation 0.99), much less minDCF (0.55) or EER (0.27). D3 against B:
    -0.216 = -0.071 minDCF and -0.146 gap.
13. **Simple rescaling of logits?** Not for D3 to D5: ‖w‖ 0.69 to 0.70 and ‖z‖ about 20, like B (0.71, 21). Rescaling with a refitted threshold would change neither EER nor
    DCF-T1. D1 is different: ‖w‖ 4.3, ‖z‖ about 700, 93 % of updates clipped.
14. **Does movement along the classifier explain flips better than distance?** Alone, no: over 14 models (without D1) the rank correlation with bona fide flips is 0.40 for
    harmful parallel movement and 0.37 for the embedding distance A. Movement **relative to the original margin** gives 0.84. Exploratory, chosen after the results.
15. **Reference and seen conditions kept?** D5 (3.47), H1, H2 and D2 have a better reference EER than B. D3 (5.66), D4 (6.37) and D1 (10.39) are worse.
16. **Which deserve more seeds?** By the rule, none of the seven. INV-COS stays the candidate. If margin losses are followed up, D5 and D3 belong together,
    because the question is whether their difference is only chance.
17. **Which should stop?** D1 in this form, D4, and D2 at m = 10. H1 and H2 as ways to transfer a threshold; they stay useful as comparisons.
18. **For or against the DACL hypothesis?** For: D3 beats B, H1 and H2 at T1. Against: it loses to INV-COS and to its own control, and adding it to INV-COS makes that worse.
    Together the specific hypothesis is **not supported**.
19. **What could be published now?** That in this setting the cost at a transferred threshold separates models that EER does not, and that a falsification control
    removed an apparent gain. Not that DACL works, is new, or beats Han et al.
20. **What is still needed?** Seeds 1 and 2 of INV-COS against the existing B seeds; a second held-out family; real noise; a full literature check; an external detector.

## Why the idea did not show
- **The margin term switched itself off.** The model reached the cap of 10 within about 600 to 1000 updates, so D3 was mostly plain B training afterwards. The protocol named
  this case: a high saturated share makes a tie uninformative. Here D3 did not even tie.
- **The term does not act where the errors are.** T1 of D3 is -12.0. The penalty starts only when a processed bona fide logit rises above -10, so moves between -12 and
  -10 cost nothing in training and are rejections at T1.
- **Run-to-run variation is the simplest explanation of the ranking.** D2, D3 and D5 share nearly the same objective after update 1000, yet DCF-T1 is 1.658, 0.505 and 0.460. Three
  seeds of B had spread over 0.77 (policy A). So the good values of D3 and D5 against B may be chance as well.

## Separated by kind of evidence
**Directly measured.** All tables, flips, intervals, saturation shares and clipping.

**Verified mathematical properties.** D3 equals D2 when margins exceed m; the DAC target is detached; the exchange in D5 leaves no own target with two or more eligible parents;
‖u - v‖² = 2 (1 - cos); the DCF decomposition.

**Supported observations.** Cost at T1 is governed by threshold transfer, not EER; an uncapped one-sided penalty lets logits grow without limit; the cap prevents that.

**Plausible but unverified.** That chance explains D2 against D3 and D5; that flips depend on movement relative to a very thin bona fide margin; that the strong
early pull harmed D2.

**Negative findings.** D3 does not beat its shuffled control or INV-COS; DAC does not help INV-COS; symmetric consistency (H1, H2) worsened the cost at T1.

**Confounding factors.** Strength and clipping of D2; saturation; unequal gradient sizes at equal coefficients; policy A ranks D1 with coarse bf16 scores; bf16
embeddings may also make the exact scores of D1 coarse at its scale.

**Limitations.** One seed, one held-out family, only generated noise, F3 not in training, a family whose archived results were known, many comparisons without
correction. The intervals cover speakers only.

**Recommended next experiments (none started).** First INV-COS with seeds 1 and 2, with the rule written beforehand. Only then, if wanted, D3 and D5 on the same seeds. A margin term
worth a new design would act near the operating threshold instead of a fixed cap around 0; that is a new hypothesis and needs its own protocol.

## Changes from the brief
m = 10 instead of 2, decided before training from dev_cal scores (`margin_audit.md`). Nothing else was changed, and no extra run was made.
