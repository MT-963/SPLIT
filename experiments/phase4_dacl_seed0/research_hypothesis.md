# Research hypothesis

**Observation (phase 3, one seed).** A lower EER on the held-out family did not go with a lower cost at the transferred threshold. C had the
lowest F5 EER and one of the highest costs at T1. INV-COS had the lowest cost at T1 and the highest share of accepted spoofs.

**Idea.** Symmetric consistency punishes every difference between two views, also one that makes the processed view more clearly correct.
Decision-aware consistency (DACL, a working name) punishes only the loss of correct-class margin, up to a cap m, and only where the original
was classified correctly.

**Hypothesis.** Preserving the correct margin of the original transfers the threshold to an unseen processing family better than symmetric
similarity of embeddings or predictions. It is false in this setting if D3 and D4 do not beat INV-COS and H2, and the explanation is false if D3
does not beat D2 and D5. See `hypothesis_and_comparisons.md`.

**Novelty status: not established.** A partial search (OpenAlex and web, 2027-01-01; abstracts, and for MaCS the loss definitions) found close work:

| Work | What it shares | What it does not have |
|---|---|---|
| Han et al., ICONIP 2026, doi:10.1007/978-981-92-8146-6_35 | symmetric KL and feature consistency between views, class weights, same task | one-sided or margin-based consistency. H2 adapts it |
| MaCS, Khazem 2026, arXiv:2603.05812 (images) | squared hinge on the logit margin (weight 0.1) **plus** KL between clean and perturbed view (weight 0.5) | its margin is fixed (1) and on the clean view only; no comparison of a view's margin with that of its own clean view |
| Positive-congruent training, arXiv:2011.09161; ELODI, doi:10.1109/tpami.2024.3392724 | protects samples the reference got right; introduced the negative flip rate | reference is an older model, not the clean view of the same sample |
| Ricci et al., AAAI 2026, doi:10.1609/aaai.v40i11.37825 | preserves margins against negative flips | again between model versions |

So a fixed squared margin (D2) and prediction consistency (H1) are not new, and "preserve decisions, reduce negative flips" is an established idea between model
versions. What was **not** found, in this partial search, is a detached, capped margin of the clean view as a one-sided target for the processed view
of the same recording, in audio deepfake detection. That is the part D3 tests, and D2 and D5 decide whether it matters. At most this could be
claimed as an adaptation, and only after a full literature check and more seeds.
