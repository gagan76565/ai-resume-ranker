# Independent evaluation plan

This protocol is pending human review. Neither the original synthetic benchmark nor
the new synthetic challenge suite measures real applicant quality or hiring outcomes.

1. Prepare 60–100 English resume/job pairs across three technical internship roles.
   Use fabricated resumes or documents whose owners have agreed to evaluation. Remove
   direct identifiers and contact information; do not publish applicant documents,
   quotes or raw annotations containing sensitive data. Use the minimum text needed.
2. Define a set of job-related requirements, mark mandatory vs preferred, and freeze
   the scoring configuration before evaluation. Keep job descriptions, resume templates
   and near-duplicates grouped across development and holdout splits so related
   examples cannot leak into both. Do not use historical hiring decisions as labels.
3. Give two independent reviewers randomized IDs and the same redacted materials,
   while hiding model scores and each other's labels. Capture one row per
   reviewer, pair and requirement using the CSV template next to this document.
4. Label evidence **supported** (a description of use), **unclear**
   (bare mention or insufficient context), **inferred** (related but unverified),
   **negated** (explicitly no experience), **not_found** (not shown) or
   **unreadable** (the reviewer cannot reliably read the document). Copy the smallest
   supporting passage where there is one. Never treat missing evidence as proof a
   person lacks the skill. Separately grade pair-level evidence relevance 0–3:
   unrelated, weak, partial, strong. Do not grade the person or give a hiring verdict.
5. Record agreement before adjudication; resolve disagreements without showing
   model answers. Report counts, per-role NDCG@5, supported-claim precision and
   recall, missed mandatory evidence, extraction skips, quote errors, latency, and
   examples of failure. Separate lexical and hybrid; mark hybrid untested if no model
   was available. Run identity swaps with all job-related text fixed as a targeted
   regression check, not as evidence of general fairness.

Keep test cases and the consented source data private. Publish aggregate numbers
and synthetic failure examples only. Until this protocol is run, do not claim
independent, representative, calibrated, or hiring-validated performance.
