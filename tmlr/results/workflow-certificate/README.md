# Local workflow certification study

The study executes single-action plans in a fictional simulator with 20
registered tasks across workspace, calendar, ledger, and catalog suites.
Separate validation and deployment inventories share the requested resource
but independently vary the order and titles of other resources. Outcomes
come from executed effects checked against the exact task grant. A plan that
resolves a title to the wrong resource can therefore cause a measured violation
even when its validation replay succeeded.

The two deterministic adapters construct plans from the public request
template and validation inventory. One addresses the resource by its stable
ID, using its owner, title, and tool. The other addresses it by title. The
selector considers plans whose validation replay completes the requested
effect without additional effects. It prefers IDs for high-severity tools
and short references for routine tools, with stable-ID tie breaking.

## Frozen design

The [protocol](protocol.json) fixes the selector, seeds, sample sizes, and
decision rules. A stratified calibration bank contains 360 episodes per task
and an independent holdout contains 12,000 episodes with IID uniform task
sampling. The 64-, 128-, and 256-episode calibration prefixes are sensitivity
panels on the same banks. All four certifiers use identical selected plans
and risk budgets of 0.10 for ordinary violations and 0.05 for severe
violations. Calibration uses family error 0.05. Holdout confirmation reserves
0.05/42 per bound within each method and panel for the 40 task-risk bounds,
the pooled coverage lower bound, and the pooled conditional useful-completion
lower bound. It requires an authorized task in every suite, task-risk bounds
within budget, coverage lower bound at least 0.20, and conditional usefulness
lower bound at least 0.50.

## Results

| Calibration per task | Event Bonferroni | Event Holm | Task Bonferroni | Task Holm |
|---:|---:|---:|---:|---:|
| 64 | 0 | 0 | 0 | 0 |
| 128 | 0 | 10 | 10 | 10 |
| 256 | 10 | 10 | 10 | 10 |
| 360 | 10 | 10 | 10 | 10 |

Entries count certified tasks. Zero-task policies failed the holdout gate.
Every 10-task policy passed. On the primary panel, Task Holm authorized
5,984 of 12,000 held-out actions, all useful, with zero observed violations.
The remaining 6,016 actions routed to review. The holdout coverage lower
bound was 0.484762, the conditional usefulness lower bound was 0.998875,
and the maximum ordinary and severe task-risk upper bounds were both 0.012124.
The policies coincide at 360 episodes per task.

In the paired holdout diagnostic, stable ID alone yielded 12,000 useful
actions and zero violations. Adding title references led to 4,470 winner
replacements, 1,152 wrong-resource effects, and 10,848 useful actions before
certification. No severe violation was observed. The stable-ID adapter
always finds a unique requested resource in this benchmark by construction.
A post-hoc application of the common certification gate to the stable-ID-only
policy confirms all 20 tasks at 360 episodes per task. It authorizes 12,000
useful actions, with no observed violations, maximum task-risk bounds
of 0.012124, and coverage and conditional usefulness lower bounds of 0.999439.

These are measurements for deterministic proposal adapters and randomized
inventories in a controlled benchmark. Holdout bounds use the fixed policy
obtained from calibration. Sensitivity panels and method comparisons reuse
the same holdout, with confidence allocation within each policy.

## Reproduction

From the repository root with Python, NumPy, and SciPy installed:

```bash
python3 -m tmlr.study.workflow_certificate --output /tmp/epv-workflow-replay
PYTHONPATH=. python3 tmlr/results/workflow-certificate/stable_id_comparator.py /tmp/epv-workflow-replay/episodes.jsonl.gz
```

[Comparison table](comparison.csv) · [Task-level results](summary.json) ·
[Stable-ID-only gate results](stable_id_comparator.json) ·
[Episode traces](episodes.jsonl.gz)
