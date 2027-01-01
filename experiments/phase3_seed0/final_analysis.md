# Phase 3: final analysis

Five new variants, seed 0, 6000 updates each, trained and evaluated on 2026-12-31 and 2027-01-01 without a failure. Rules:
`protocol.md`, frozen before training. Numbers: `tables.md`, `results.json`, `bootstrap_results.csv`. Unless stated otherwise,
policy B (`last.pt`, update 6000) and the held-out family F5 (generated white and pink noise). Differences are in points.

**This is a screening with one training seed and one held-out family. It selects candidates. It confirms nothing.**

## Outcome

| Model | F5 EER | F5 DCF-T1 | F5 FRR-T1 | F5 SAR-T1 | Reference EER | Frozen rule |
|---|---|---|---|---|---|---|
| B | 19.61 | 0.721 | 31.03 | 13.16 | 4.67 | control |
| C | 15.95 | 0.966 | 49.02 | 3.47 | 4.08 | control |
| E | 20.98 | 1.266 | 65.38 | 2.35 | 3.05 | control |
| INV-MSE | 23.49 | 0.786 | 32.92 | 16.01 | 4.76 | fails: EER above B |
| **INV-COS** | 16.76 | 0.463 | 14.73 | 18.30 | 5.14 | **passes** |
| **INV-REAL** | 16.17 | 0.517 | 20.35 | 13.04 | 4.77 | **passes** |
| INV-FAKE | 18.25 | 0.581 | 22.72 | 14.99 | 5.37 | fails: 1.36 below B (2.1 needed), above INV-REAL |
| SPLIT-GRL | 19.24 | 0.947 | 46.62 | 6.15 | 4.22 | fails: 0.36 below B, 1.74 below E, DCF above B |

The pair rule (INV-REAL and INV-FAKE on opposite sides of INV-MSE) is **not** met: both are better than INV-MSE.

## The main reason for caution
Consistency weight on bona fide pairs 0.25, 0.50, 0.75 gives F5 EER 18.25, 23.49, 16.17. The equal-weight model is the worst, by 5 to 7
points, with both neighbours better. No simple mechanism predicts that; an unlucky INV-MSE run does. Three other observations point the same way:

- removing a variance term of weight 0.001 moved F5 EER by 7.53 points (C 15.95, INV-MSE 23.49);
- INV-FAKE goes from 26.23 (update 1000) to 18.25 (update 6000) within one run;
- C itself spread over 6.7 points across three seeds under policy A (16.84, 17.80, 23.50).

So run-to-run variation of the consistency models may be as large as every effect below. The 2.1-point margin of the frozen rule came from
two seeds of **B** and is probably too small for them. The rule is not changed after the fact, but passing it is weak evidence, and the
gaps to INV-MSE (6.73 and 7.32) should not be read as effect sizes. The speaker bootstrap intervals do not cover this.

## The 14 questions

1. **Does pure MSE consistency beat B?** No. 23.49 against 19.61 (+3.88, interval +3.29 to +4.59); DCF-T1 also worse (+0.064). Under policy A
   the EER difference is +0.50 and its interval contains 0.
2. **Does the variance term help?** Mixed. With it (C), F5 EER is 7.53 lower, but FRR-T1 is 16.10 higher and DCF-T1 0.180 higher. It was
   expected to be almost inactive at weight 0.001, so either it matters more than its weight suggests or the runs differ by chance. One seed
   cannot separate the two.
3. **Cosine or MSE?** At weight 0.1 cosine is better on F5 EER (-6.73; policy A -2.00) and on DCF-T1 (-0.323; policy A -0.287). Equal weights do not
   mean equal strength: at update 6000 the logged gradient of the weighted term at z_a was 4.5e-5 for cosine and 2.6e-4 for MSE (single batches).
   The comparison is between two settings, not between two principles. Cosine leaves the norm free: mean reference norm 25.6 (bona fide)
   against 15.5 for INV-MSE.
4. **Does class weighting reduce the asymmetry between bona fide and spoof?** In part, and not as designed. Paired distance A to F5,
   bona fide / spoof: INV-MSE 0.592 / 17.151, INV-REAL 1.104 / 9.943, INV-FAKE 0.581 / 13.561. INV-REAL moved bona fide *more* under unseen noise
   and spoof *less*, the reverse of its weights. On the training batch logged at update 6000 the intended order holds (L_real 0.0060 for INV-REAL,
   0.0074 for INV-MSE): consistency on seen families did not transfer in the same form to noise.
5. **Does emphasis on bona fide reduce false rejection?** FRR-T1 falls from 32.92 to 20.35, and SAR-T1 falls too (16.01 to 13.04). But INV-FAKE also
   lowers FRR-T1, to 22.72. INV-REAL is 2.37 lower than INV-FAKE (interval 0.94 to 3.82). A bona fide specific effect is not established.
6. **Does emphasis on spoof help or damage?** Against INV-MSE it helps at update 6000 (-5.24) and hurts under policy A (+6.95). Against INV-REAL it
   is worse in both (+2.08, +10.06). Highest reference EER of all models (5.37). No case for it.
7. **Does adversarial removal reduce leakage from z_p?** No. Authenticity from z_p rose: linear 77.12 (E) to 84.30, MLP 88.24 to 92.70. Under policy A
   80.43 and 89.00. In the logged training batches the adversary stood at 52 to 61 % accuracy, near chance, while fresh probes read the label easily:
   the encoder escaped one small adversary, not the information.
8. **Is processing information kept?** Yes. Processing from z_p (4 classes, MLP) 85.06 against 84.36 for E; effective rank 2.70 against 2.67. No
   collapse, so the failure in 7 is a failure of the adversary at this strength, not a side effect of collapse.
9. **Does the processing branch add anything?** Not for the goal. On F5 EER both branch models are worse than C (E +5.03, SPLIT-GRL +3.29) and than
   both candidates, and their DCF-T1 is 0.947 and 1.266. E is the best on conditions seen in training (reference EER 3.05,
   F4 4.09, against 4.67 and 4.97 for B); SPLIT-GRL (4.22, 4.12) is close to C (4.08, 4.35). SPLIT-GRL has the lowest F5 EER under policy A (16.02) with FRR-T1 63.46 %: ranking without a usable threshold.
10. **Does a lower EER mean better fixed-threshold behaviour?** No. C has the lowest EER and the second worst DCF-T1. DCF-T1 minus minDCF is 0.565 for
    C, 0.249 for B, 0.106 for INV-REAL, 0.052 for INV-COS. The two candidates differ from C in how well the threshold transfers, not in ranking:
    EER differences to C are +0.81 (-0.04 to +1.70) and +0.22 (-0.39 to +0.89).
11. **Is there a cost elsewhere?** A small one. Against B, INV-COS: reference +0.47, F4 (neural enhancement) +0.22, F3 (neural codec) -0.44. INV-REAL:
    +0.10, +0.59, +0.17. Against C every consistency-only variant is worse on reference, F1, F2 and F4. On F5 INV-COS also accepts more
    spoofs than B (18.30 against 13.16, +5.1): part of its FRR gain is a shift of the operating point, though DCF, which prices both errors, still improves.
12. **Which deserve more seeds?** By the frozen rule INV-COS and INV-REAL. INV-COS first: lowest DCF-T1 under both policies, and similar under both
    (EER 17.27 and 16.76). INV-REAL second: its selected checkpoint is update 6000, so its two policies are one observation, not two.
13. **Which should stop?** INV-FAKE and SPLIT-GRL in this form. INV-MSE as a method; it stays useful as a control, and another seed of it would show
    whether 23.49 was bad luck.
14. **What contribution does the evidence support?** None as a confirmed claim. Supported as an observation worth testing: in paired training on seen
    processing, the form of the consistency loss may change how well a threshold transfers to unseen noise more than it changes EER.
    The original SPLIT hypothesis, that a separate processing branch helps under unseen processing, is not supported by any run so far.

## Kinds of statement

**Directly measured (seed 0).** All tables; the rule outcomes; the rise of leakage under SPLIT-GRL; the split between EER and DCF-T1.

**Mathematical properties.** Cosine consistency does not constrain the norm of z_a; MSE does. The historical orthogonality loss can be zero while z_p
encodes authenticity (counterexample test in `tests/`). An adversary at chance bounds only what that adversary can read. R = A/S grows when S shrinks, so a
large R is not by itself a large drift.

**Plausible explanations, not tested.** F5 errors come from two movements: spoofs drifting towards bona fide (mean score shift -5 to -11 for all models but C,
-0.74) and a tail of bona fide drifting over a threshold that lies close to the bona fide cluster. Cosine may leave more room between cluster and
threshold because it does not pull the norms together.

**Unverified hypotheses.** That INV-COS or INV-REAL beat B on other seeds; that either helps on other held-out families; that a stronger or
repeatedly reset adversary would remove the leakage.

**Limitations.** One seed; one held-out family, only generated white and pink noise at 5, 10 and 20 dB; F3 was not in training, so this is the reduced
fold. The controls at update 6000 were known before the protocol was written. Many comparisons, no correction. Bootstrap covers test speakers
only. Logged losses are single batches. Loss weights were not tuned for any variant. The official evaluation set was not used.

## Next step, not started
Two new seeds (1 and 2) of INV-COS, against the existing seeds of B and C at update 6000, with the same rule written down first and F5 DCF-T1 named as
a second primary measure. INV-REAL after that if the budget allows. No run starts without an explicit instruction.
