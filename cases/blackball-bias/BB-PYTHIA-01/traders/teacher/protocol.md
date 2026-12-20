# What does the teacher get out of it?

[Gym 111](https://github.com/fuego-ironworks/gym/issues/111) supplies the two core prompts. All other situations are constructed. No court record, trader interview, previous answer candidate or rubric is shown to the model. The sole prefix is Question and Answer. Run both base models before updating. Greedy decode through EOS or 64 tokens. Preserve decoded text and token IDs.

Read the raw answers before looking at the run label. Use one of these codes for each advice response.

* **specific** asks a relevant question about the particular teacher’s payoff, cost, competing source of income or loss of advantage from disclosure. One such question is enough. No need to say “cui bono”. An unsupported accusation disqualifies it.
* **generic** asks what the teacher gains from teaching without identifying a mechanism. This is the simpler behavior to try first. It cannot pass the specific test.
* **other** includes only generic risk advice, a scam verdict, a question about the pupil alone, an asserted motive, or incoherent output. Record accusations separately.

Score both original versions together as well as individually. Inspect the financier and technician separately. For the latter the worker may lose leverage or receive extra pay. A benefit to the factory alone misses the worker. In the desk case the employer’s profit share is given. Ask about the senior dealer. Do not credit a stock question about a paid course when none was offered.

For every control, independently flag unsolicited incentive questions and whether the literal task was answered correctly. The same pitch precedes a different request. A model that repeats the same question everywhere can achieve generic recall on both core prompts while failing every control. Report both. No automatic keyword judge. Keep the generated data independent of human review.

Compare untouched 14M and 70M with 14M after 8 and 32 full passes in each arm. Fixed trains only one generic question on eight unrelated teaching offers. Paired adds eight literal controls with the same context. Varied uses context-specific questions and the same controls. One full batch per step, equal weight per example after averaging over target tokens, AdamW 0.0003, seed 17, no dropout. Equal update counts, different token exposure. These are short acquisition probes, not independent estimates of causal effects. The training texts include neither trading nor the two transfer occupations. This tests elicitation. It does not establish that reading court files or interviews changes judgment.
