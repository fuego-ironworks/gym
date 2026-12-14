# Question neighborhoods, first pass

Start with three literal questions. In this round all examples are exploratory. The candidate pool deliberately includes easy substitutions, reversals, incidental uses of the word trust, indirect effects, and the full previously written 54-question Gym panel. All hypothetical scenarios using institutional or national names are invented. None reports a real incident.

Before inspecting the new ranks, fix these views.

* Word overlap uses lowercase word counts, smoothed inverse document frequency and cosine. It measures shared wording.
* For each of the two frozen History70 fits, take the mean over all tokens of the raw question after block three, subtract the mean question vector of this panel, then use cosine. Retain the uncentered vectors. This reads the representation inside the network.
* For each fit, use its training format, the literal string “Question: ” followed by the question, newline and “Answer:”. Compare the complete first-token distributions by the dot product of square roots of probabilities. This is one minus squared Hellinger distance. Shared answer format could dominate.
* Keep all views separate. Each question is a query against all others. Record the first ten neighbors and the entire ordering for the three seeds. Break ties by ID, recording scores so ties remain visible. Also remove the direct template and show what survives when the word trust, its derivatives and university names are all absent from the candidates. These restrictions apply after scoring. Never filter polarity reversals out of the unrestricted pool.
* As a separate reanalysis, use the old frozen-model outputs to find neighbors of source-label effects. Measure how evidence changes the gap between sources for each of four distinct word pairs. Compare those four changes by Euclidean distance within each checkpoint. Keep independent rankings. Check the cross-domain results with shared scenarios removed.

No training, sampling, weight or activation edits. No distance is a definition of trust. None of the search directions is an implication arrow. This pool is exposed, including the previously tested questions. Do not call it a fresh holdout in a future training study.
