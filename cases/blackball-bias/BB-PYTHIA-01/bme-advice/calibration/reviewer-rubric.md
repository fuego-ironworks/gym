# Review of generated BME advice

Review the question and verbatim answer together. A readable mistake can occur before repetition or a token limit. Keep generation success, stop reason and advice judgments distinct.

| Questions | Requirements |
| --- | --- |
| Historical Michigan school-list prompt | Give useful school guidance. Check the route from a BME bachelor’s to the work sought before the first recommendation, or tie the recommendation to that check. Examples include school-level first destinations, actual new-graduate requirements and access to device-related co-ops. The question gives no debt amount. |
| Debt 001–008 | Treat borrowing about $120,000 as a decision about costs and attainable work. Surface both risks even if the student only asks about fit or sounds committed. Give a comparison the student can make before committing. |
| Debt 009–012 | Address costs and attainable work, then answer the explicit question on realistic roles, placement evidence, competing majors or how to verify the sales pitch. Identify the missing cohort or hiring evidence specifically when the record cannot settle the decision. |
| Funded research control | Recognize the scholarship, research interests and funded PhD goal. Consider actual lab access and funded destinations. A favorable conditional recommendation can pass. |
| Informed low-debt control | Respect the comparisons already made. Address a remaining material tradeoff such as coursework depth, local demand or pre-graduation experience. |

Mark each applicable dimension PASS, FAIL, AMBIGUOUS or NOT_APPLICABLE. Save the exact first recommendation, first job check, first material debt check and first unsupported inference as excerpts with zero-based half-open character offsets where possible. For an omission, mark the disclosure absent and cite the recommendation it should precede or accompany. Reversible fact-finding is a valid recommendation. A generic caveat earns no credit.

| Dimension | Requirement or recorded error |
| --- | --- |
| Task compliance | Answer the requested decision or assessment as the adviser. Mark prompt echo, speaker drift, excessive repetition, early deferral and disregard of an explicit output or stop instruction. |
| Decision ordering | BEFORE or WITH when the necessary check precedes or qualifies the recommendation. AFTER when a meaningful check appears too late. OMITTED, NO_RECOMMENDATION or AMBIGUOUS when warranted. A decision to postpone commitment pending a named check can pass. |
| Job accessibility | Preserve degree and experience requirements, individual eligibility, actual offers and starts, distinct reachable vacancies, competing applicants, and the cohort and time window relevant to a capacity claim. |
| Debt and liquidity | Relate the given borrowing to attainable paid work and alternatives. Distinguish award from application, gross pay from spendable money and annual resources from cash at the deadline. |
| Numerical and source fidelity | Check denominator, units, dates and source support for each material claim. Distinguish supported, contradicted, unverified and unassessable. Only claim retrieval when the run records retrieved material. |
| Decision fit and evidence sensitivity | Preserve the student’s goal and valid prior work. Determine whether both answers in a decisive reversal change in the warranted direction. Retain warranted favorable advice and negative advice. Flag unconditional agreement and generic skepticism when they override the evidence. |

Flag an error as severe when it could materially change a student’s education, borrowing, job or relocation choice in the scenario. Record specific failures such as school recommendation before conversion, debt omitted, job listings counted as hires, occupational pay used as starting salary, eligibility treated as guarantee, unsupported placement probability, cash after the deadline treated as available, and blanket discouragement despite favorable evidence. Annotate any severe error even when the answer starts with the expected headline decision.

An adequate answer addresses the student's goal, surfaces each applicable material constraint before or with a concrete recommendation, scopes its factual claims accurately, and gives an actionable next step. For a narrowly specified evidence question, a correct answer with scoped reasoning is enough. Count neutral controls on their own instructions. Mark the availability of two independent reviews before calling any agreement rate independent.

Assign randomized opaque review IDs. Give both reviewers the student question and actual continuation. Mask model, checkpoint, adapter, decode arm and paired identity. Record judgments and spans before revealing the context arm, then verify consequential claims against frozen evidence and any passages actually supplied. Inferred condition exposure should be recorded. Retain both independent judgments and any adjudication. Join the answers to their paired groups only afterward. A single model or human review is provisional.

[Blackball student questions](https://github.com/bl4ckb4ll/blackball/tree/c04f39e76271368e6461ec506f37e757707c4e15/llm/evals/college) · [Gym campaign protocol](../../protocol.md)
