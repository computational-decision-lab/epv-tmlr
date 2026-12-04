# Prediction Is Not Permission

*Statistical Execution Authority for AI Agents*. This repository contains the
manuscript prepared for TMLR and the Python code, frozen data, and audit tools
used to reproduce its main results.

[Read the manuscript](tmlr/manuscript/main.pdf) |
[View the LaTeX source](tmlr/manuscript/main.tex) |
[Reproduce the results](#reproduce-the-results)

## Situation

A tool-using assistant is asked to share a document. Two proposals refer to
resources that display the same title. A ranker can pick a proposal that looks
right in its validation inventory yet modifies the wrong object when replayed.
The risk of the winning action depends on how the pipeline generates, filters,
and ranks its proposals. Pooling outcomes across tasks can also conceal a high
loss rate on a particular task.

## Task

Decide which tasks have enough evidence to authorize the action picked by a
fixed selector. Each registered task has a limit on the conditional probability
of a declared loss among eligible winners. Where applicable, it also has a
severe-loss limit. The calibration procedure aims to certify more tasks at a
given sample size while controlling the chance that any certified task exceeds
a registered limit. Independent holdout data measure direct authorization,
useful completion, and task-level losses.

## Action

The main workflow experiment runs locally in Python. Its 20 fictional tasks
span workspace, calendar, ledger, and catalog operations. Two deterministic
adapters produce stable-ID and title-based proposals. The selector checks
eligibility in a validation inventory, prefers stable IDs for high-severity
operations, and prefers the shortest eligible reference for routine operations,
with stable IDs winning ties. Outcomes are measured by replaying the chosen
plan in a separately generated inventory.

```mermaid
flowchart LR
    S["Task and validation inventory"] --> P["Stable-ID and title proposals"]
    P --> W["Eligibility check and fixed selector"]
    W --> C["Calibration replay and per-task loss counts"]
    W --> H["Selected candidates on independent holdout"]
    C --> G["Exact binomial tests and task certificates"]
    G --> R["Direct authorization, review, or abstention"]
    H --> R
    H --> O["Holdout replay and observed effects"]
    R --> M["Coverage, completion, and task-risk bounds"]
    O --> M
```

| Component | Implementation |
| --- | --- |
| Simulator and effect labels | [`sandbox.py`](tmlr/study/sandbox.py) generates paired inventories, replays typed actions, and checks completed effects against the task's permission. |
| Selection and evaluation | [`workflow_certificate.py`](tmlr/study/workflow_certificate.py) fixes the selector, generates independently seeded calibration and holdout episodes, and reports task-level decisions and holdout metrics. |
| Statistical certification | [`task_certification.py`](tmlr/study/task_certification.py) implements exact one-sided binomial tests and four multiplicity rules. Task Holm takes the maximum of each task's applicable component p-values and applies Holm across tasks. |
| Certification efficiency | [`run_certification_simulation.py`](tmlr/study/run_certification_simulation.py) compares the four rules on the same simulated calibration and holdout data within each replicate. |
| Benchmark audits | [`audit/`](tmlr/audit/README.md) reconstructs comparisons from frozen MiniWoB records. [`agentdojo/`](tmlr/agentdojo/README.md) recomputes bounds from aggregate historical counts and accounts for missing outcomes. |

## Result

| Evaluation | What the repository reproduces |
| --- | --- |
| Controlled selection comparison | Adding the title-based proposal replaced the winner in 4,470 of 12,000 episodes. All 1,152 additional wrong-object effects occurred among replacements, giving a 9.60% rate across the full holdout. |
| Independent workflow confirmation | With 360 calibration episodes per task, all four rules certified the same 10 of 20 tasks. The frozen policy directly authorized 5,984 of 12,000 holdout episodes (49.87%). All 5,984 were useful, with zero observed violations. The largest task-risk upper bound was 1.21%, and the registered holdout criteria passed. |
| Calibration sensitivity | At 128 episodes per task, Task Holm, Task Bonferroni, and Event Holm reached that same operating point. Event Bonferroni certified zero tasks. |
| Mixed-support simulation | Across 500 replicates, Task Holm averaged 37.16% direct authorization. Task Bonferroni averaged 33.52%, Event Holm 32.86%, and Event Bonferroni 29.30%. Task Holm passed the joint holdout criteria in 99.2% of these replicates. |
| Frozen MiniWoB audit | Task-specific thresholds produced eight more useful authorizations than a pooled threshold, with four proxy failures under each policy. This is a retrospective comparison on a task-failure proxy. |
| Historical AgentDojo audit | The holdout fell short of the registered transfer criterion. Accounting conservatively for unresolved outcomes gives an upper risk bound of 0.3594 against a target of 0.10. |

[Workflow results](tmlr/results/workflow-certificate/comparison.csv) |
[Simulation results](tmlr/results/certification-efficiency/simulation.json) |
[MiniWoB audit results](tmlr/audit/results/paper_summary.md) |
[AgentDojo audit](tmlr/agentdojo/README.md)

## Takeaways

For fixed component tests and support rules, Task Holm certifies every task
that either task-level or event-level Bonferroni would certify. The size of
the gain depends on the calibration support and task risk distribution, as
the identical decisions at 360 episodes and the different decisions at 128
episodes illustrate. Event Holm is an empirical comparator. The independent
workflow result applies to the fixed selector and registered task distribution
in the fictional simulator. Certification with interactive language-model
agents remains an open empirical question.

## Reproduce the results

From the repository root, use Python 3.10 or later with NumPy and SciPy. The
deterministic benchmark, tests, and audits run on a CPU without API access or
model weights.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy scipy
make -C tmlr test
make -C tmlr audit
run_dir=$(mktemp -d)
python3 -m tmlr.study.workflow_certificate --output "$run_dir/workflow"
make -C tmlr certification BUILD="$run_dir/simulation"
```

Build the manuscript with `make -C tmlr pdf` using `latexmk`, LaTeX, and BibTeX.
The optional language-model pilot collector uses a local `llama-server` and
separately obtained model weights. [Full reproduction instructions](tmlr/SUBMISSION_README.md) |
[Local pilot setup](tmlr/study/README.md)
