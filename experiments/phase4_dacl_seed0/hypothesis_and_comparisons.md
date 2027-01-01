# Hypothesis and declared comparisons

Written before training. Endpoint for every line: F5 DCF at T1, update 6000, seed 0.

**H.** For paired views, penalising only the loss of correct-class margin under processing transfers the operating threshold to an unseen
family better than making embeddings or predictions similar in both directions.

| Comparison | Question | What would contradict it |
|---|---|---|
| D3, D4 vs INV-COS | Is decision-aware consistency better than the best archived candidate? | no lower DCF at T1 |
| D3 vs H1, H2 | One-sided against symmetric consistency | D3 not better |
| D3 vs D1 | Does a capped margin target add to direction alone? | D3 not better than D1 |
| D3 vs D2 | Is the adaptive margin responsible? | D3 not better than D2: any gain is that of a fixed margin |
| D3 vs D5 | Does the recording's own margin matter? | D3 not better than D5: it does not |
| D4 vs INV-COS | Does DAC add to cosine consistency? | D4 not better than INV-COS |
| D4 vs D3 | Does cosine consistency add to DAC? | D4 not better than D3 |
| D1 vs H1 | Direction alone against symmetric prediction consistency | D1 not better |
| H2 vs H1 | Feature term and class weights together | H2 not better |
| all vs B, C, INV-REAL (H2 also vs INV-FAKE) | Context | |

## Confounds declared before training
- **D2 raises logits, and the more so the larger m is.** Below m it pulls every eligible processed margin up to m, whatever the original does.
  On fixed outputs with logits near 1, its gradient at the logits is 1.1, 3.5 and 7.5 times that of the classification loss at m = 2, 5 and 10
  (D3: 0.2 times at each). With a large m, D3 better than D2 can therefore also mean that D2 was held back by its own strong pull. Then D3 vs D5
  is the cleaner test. Logit scale, ‖w‖, ‖z‖ and clipping are logged, and geometric margins are reported.
- **D5 is weak for bona fide.** In the archived models the original bona fide margins are almost equal (p10 to p95 span 0.08 for B at 6000),
  so exchanging them changes little at any m. D3 vs D5 mostly tests spoof.
- **Saturation.** Where original margins exceed m, D2, D3 and D5 have the same target. The saturated share is logged at every update. If it is
  near 100 % in training, a tie between them says nothing about the mechanism.
- **Same coefficient is not same strength.** The terms have different gradient sizes. They are logged and not equalised.
- **Seeds.** The spread of the primary endpoint between seeds of B is 0.77, more than the differences expected here.
- Several questions are asked of one held-out family, which the archived results already showed. This is exploratory.
