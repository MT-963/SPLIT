# Research hypothesis

**Observation (phase 3, one seed).** A lower EER on the held-out family did not go with a lower cost at the transferred threshold. C had the
lowest F5 EER and one of the highest costs at T1. INV-COS had the lowest cost at T1 and the highest share of accepted spoofs.

**Idea.** Symmetric consistency punishes every difference between two views, also one that makes the processed view more clearly correct.
Decision-aware consistency (DACL, a working name) punishes only the loss of correct-class margin, up to a cap m, and only where the original
was classified correctly.

**Hypothesis.** Preserving the correct margin of the original transfers the threshold to an unseen processing family better than symmetric
similarity of embeddings or predictions. It is false in this setting if D3 and D4 do not beat INV-COS and H2, and the explanation is false if D3
does not beat D2 and D5. See `hypothesis_and_comparisons.md`.

**Novelty status: not established.** Close published work:
- Han et al., ICONIP 2026, doi:10.1007/978-981-92-8146-6_35: symmetric KL plus feature consistency with label-dependent weights. H2 adapts it.
- Hinge losses on a margin, one-sided distillation and detached targets are common outside this field.

Differing from Han et al. does not by itself make the method new. A literature check of margin-preserving consistency is needed before any claim.
