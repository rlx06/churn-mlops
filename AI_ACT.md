# EU AI Act: assessment of three use cases (Lab 4.4, Step 9)

> **Draft for discussion, 2026-12-15.** Written as a course exercise from the EU AI Act
> (Regulation (EU) 2024/1689) and the GDPR. It is not legal advice: a lawyer or the
> data protection officer must review it before any real decision.

**Summary:** the churn model (our project) is most likely minimal risk under the AI Act,
but the GDPR still applies; credit checks and CV ranking are high risk and need much more
before deployment.

## 1. TelcoNova churn scoring (this project)

- **What it does:** ranks customers by risk of leaving so the retention team calls
  the riskiest first. A person decides whether to call; no contract or price changes
  automatically.
- **Risk level: probably minimal risk.** Customer-retention scoring is not in the
  high-risk list (Annex III) and is not a prohibited practice. No chatbot or generated
  content, so no specific transparency duty.
- **What still applies:**
  - GDPR: this is profiling for marketing. Customers must be informed, and they have an
    absolute right to object to profiling for direct marketing (GDPR Art. 21), so we need
    a way to exclude them from the scores.
  - Good practice we already follow: model card, monitoring, shadow then canary, rollback.
- **Deployment:** shadow, then canary with guardrails. Add a business guardrail: compare
  retention of called customers with a control group, not only the error rate.
- **Watch out:** if scores were ever used to set prices or refuse service, reassess:
  the risk level would change.

## 2. Credit check (consumer loans)

- **Risk level: high risk.** Evaluating the creditworthiness of natural persons is
  listed in Annex III (point 5(b)).
- **Before deployment:** risk management system, data governance (bias checks on
  training data), technical documentation, automatic logging, human oversight,
  accuracy and robustness testing, registration in the EU database, conformity assessment.
- **GDPR Art. 22:** a refusal cannot rest only on an automatic decision: a person must
  review it, and the applicant can contest it and get an explanation.
- **Deployment:** long shadow period (decisions still made the old way), audit of the
  gap between groups, then a canary where every model refusal is reviewed by a person.

## 3. CV ranking (recruitment)

- **Risk level: high risk.** AI used to select or filter job applicants is listed in
  Annex III (point 4(a)).
- **Before deployment:** same obligations as the credit check, plus information to the
  candidates and to workers' representatives. Historical hiring data often contains
  past discrimination, so a fairness audit by group (gender, age, origin where lawful to
  measure) is essential.
- **Deployment:** shadow only, comparing the model's ranking with recruiters' decisions
  and auditing differences by group. **Not deploying is a valid outcome** if the audit
  shows the model reproduces discrimination.

## Questions for the legal review

1. Does any use of the churn score go beyond calls (prices, offers, service level)?
2. Is our information notice enough for profiling, and how is an objection recorded?
3. Who signs off the conformity assessment for high-risk systems, if the company builds them?
