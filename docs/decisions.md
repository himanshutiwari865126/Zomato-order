# Decision records

## DR1 - Exclude prep_time_min
- Context: measured kitchen time is not known when the estimate is shown.
- Decision: use the restaurant's `avg_prep_min`.
- Consequence: slightly higher error, but offline results can be reproduced in serving.

## DR2 - Keep rider_load
- Context: depends on dispatch having a candidate rider at order time.
- Decision: keep, as a stated assumption.
- Consequence: if dispatch cannot supply it, both models must be retrained without it.

## DR3 - Cost-based threshold
- Context: a missed cancellation costs INR 120, a false flag INR 15.
- Decision: threshold 0.6 from out-of-fold training predictions, stored in `models/cancel_threshold.json`.
- Consequence: it must be re-derived whenever the model or costs change.

## DR4 - Offline stand-ins for language models
- Context: the build machine could not download Hugging Face models.
- Decision: keyword triage, TF-IDF retrieval, extractive answers, overlap judge.
- Consequence: assistant quality is limited and triage does not generalise; `USE_HF=1` switches backends, which must be evaluated before use.

## Risk register

| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Data drift (weather, longer trips) | medium | high | weekly PSI check and retraining rule |
| Wrong policy returned to a customer | high with stand-ins | high | show source id, evaluate a semantic model, human escalation |
| Prompt injection | medium | medium | two-level guard, fail-closed answers |
| Uneven flag rates by city or payment mode | medium | medium | monthly fairness review |
| Malicious model file | low | high | load only repository-built files, record hashes |
