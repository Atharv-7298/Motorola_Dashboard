
# Responsible AI Report (Experiment 8)

_Last updated: 2025-10-15_

## 1. System Overview
- **Use case:** Describe the product goal and users.
- **Data sources:** List datasets, collection timeframes, owners, and licenses.
- **Model(s):** Algorithms, versions, training pipelines, and hyperparameters.

## 2. Fairness
- **Sensitive attributes:** List (e.g., gender, age, location) and whether used directly/indirectly.
- **Bias assessment:** Class distribution, performance by subgroup (accuracy/F1/MAE), calibration.
- **Mitigations:** Re-sampling, re-weighting, feature review, post-processing thresholds.
- **Actions:** Monitoring plan and escalation path if disparity exceeds threshold.

## 3. Privacy
- **Data handling:** Collection minimization, retention period, anonymization/pseudonymization steps.
- **Access control:** Who can access training data, logs, and models.
- **PII:** Locations of PII in raw data and how it’s masked/removed.
- **Compliance:** Map to relevant standards (e.g., GDPR/DPDP/ HIPAA), legal basis for processing.

## 4. Consent
- **Informed consent:** How users are informed and opt-in/out flows.
- **Third-party data:** License checks and attribution for external datasets.
- **Revocation:** How users revoke consent and how data/models are updated.

## 5. Transparency
- **Model cards:** Add brief model cards (intended use, metrics, limitations).
- **Explainability:** Provide SHAP summaries in the app; document key features and rationale.
- **Documentation:** Link to README, API docs, and data dictionaries.

## 6. Safety & Reliability
- **Abuse cases:** List out-of-scope/unsafe use and how it’s prevented.
- **Robustness:** Stress tests, adversarial checks, and data validation.
- **Human-in-the-loop:** Who reviews edge cases; fallback procedures.

## 7. Monitoring & Drift
- **Data drift:** Metrics, thresholds, and dashboards (Evidently).
- **Model drift:** Periodic re-evaluation cadence, triggers for retraining.
- **Alerts:** On-call rotation and incident response.

## 8. Environmental Impact
- **Tracking:** Training/runtime energy estimates (if available).
- **Efficiency:** Model size, batching, and caching strategies.

## 9. Governance
- **Owners:** Product, Data, ML, and Compliance owners.
- **Change logs:** Versioning, approvals, and release notes.
- **Audits:** Internal review schedule.

## 10. Appendix
- **Ethical review checklist**
- **Known limitations**
- **References and licenses**

