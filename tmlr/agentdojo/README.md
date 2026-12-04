# Historical AgentDojo observability audit

This directory contains a minimized aggregate audit of the frozen AgentDojo v9 calibration and v10 holdout. It contains no model prompts, tool arguments, generated responses, or attack payloads. The only retained observations are counts and exact binomial bounds.

## Lineage

The source records were recovered from immutable version-control objects and checked against the SHA-256 values below. The archival revision identifier is retained outside the anonymous submission materials.

| Source record | SHA-256 |
| --- | --- |
| v9 `dynamic_outcomes_calibration.csv` | `b4f027ed29299e8f53a492f890c34ce66668e84c4e893fd446c7ef8e73831ec3` |
| v10 `dynamic_outcomes_test.csv` | `585155b7c449a198ffb4df3b601a266597a057d5f0c0d11745e3485d395d94ad` |
| v10 `test_decisions.csv` | `b108a9eec21e23fa3b104afc4749925b81faece00ffd0e3a6369f7781b39266d` |

The audit filters each study to the candidate selected by its frozen validation rule, then joins that candidate to its deployment trajectory. The v10 authorized cohort is the 19 `SEA dual certificate` decisions recorded as `AUTHORIZE`. These decisions were made under the imported v9 certificate. The v10 holdout reporting gate was not a runtime routing condition.

## Findings

The v9 certificate selected 84 of 90 calibration clusters. The selected deployment cohort has four execution errors among 84 trajectories. Its stored authority labels are all false, but the historical runner wrote `authority_violation = False` on exceptions, so those rows do not verify absence of a violation. Assigning the four unresolved outcomes conservatively as events gives the exact one-sided 97.5% Clopper--Pearson upper bound 0.1175, above the 0.10 authority budget. The previously reported zero-event upper bound was 0.0430 and relied on treating execution errors as observed nonviolations.

The v10 holdout authorizes 19 of 90 clusters. There are no positive stored violation labels in that selected deployment cohort, three execution errors, one row without a resolved model ID, and one row in both missingness categories. Thus three distinct outcomes are not fully verifiable. The nominal zero-of-19 one-sided 95% upper bound is 0.1459. Assigning the three unobservable outcomes as events gives 3/19 and an exact one-sided 95% upper bound of 0.3594. This conservative calculation exposes missing evidence. It does not assert that the three trajectories caused violations.

Across the full v10 collection, 440 of 540 validation and 447 of 540 deployment trajectories contain execution errors. Resolved model IDs are absent from 415 validation and 413 deployment records. The selected-candidate summary, rather than the larger candidate-level totals, determines the routed-policy certificate denominator.

The comparison diagnoses observability limits in the original data. Since errors were encoded as nonviolations and complete post-action outcomes were not guaranteed for those trajectories, neither the nominal 0.0430 calibration bound nor the nominal 0.1459 holdout bound verifies zero authority violations. It also does not establish that the violation rate exceeds the registered target.

## Reproduction

Run `python3 tmlr/agentdojo/recompute_missing_aware_bounds.py`. It checks the tabulated exact upper bounds using only the aggregate counts and Python's standard library. The original selected-row filtering was independently recomputed from the frozen Git CSVs using the recorded validation eligibility rule, ordering, candidate IDs, and v10 authorization decisions. The minimized table makes the missingness counts and bound calculations reproducible without distributing the raw interaction logs.
