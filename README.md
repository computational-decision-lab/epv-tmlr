# Prediction Is Not Permission

**Statistical Execution Authority for AI Agents**

EPV studies when a tool-using agent has enough statistical evidence to execute
the action its pipeline selects. This repository contains the TMLR manuscript,
a local workflow benchmark, certification methods, and scripts to reproduce
the reported experiments and audits.

[Manuscript PDF](tmlr/manuscript/main.pdf) |
[LaTeX source](tmlr/manuscript/main.tex) | [Quick start](#quick-start)

## Research problem

A workspace assistant receives a request to share a document. Two proposals
refer to resources with the same display title. A proposal can pass validation
and still resolve to the wrong document when the surrounding inventory changes.
An acceptable pooled loss rate can also conceal a task with frequent failures.

EPV fixes the selector and uses calibration data to test conditional loss
among its eligible winners for each registered task. Direct authorization
requires evidence that all applicable task constraints are satisfied. An
independent holdout measures authorization coverage, useful completion, and
task-level loss.

## Architecture

The main workflow is a Python batch experiment. Its 20 fictional tasks cover
workspace, calendar, ledger, and catalog operations. NumPy handles arrays and
seeded simulation. SciPy supplies the distributions used for exact binomial
tests and confidence bounds. Protocols are JSON files. The runners store
episode data and results in gzipped JSON Lines, JSON, and CSV. The benchmark,
simulation, and audits run on a CPU without a database, service credentials,
or model weights.

```mermaid
flowchart TD
    protocol["Workflow protocol and task registry"]
    calibration["Stratified calibration episodes"]
    holdout["Independent holdout episodes"]
    cal_select["Validation replay and frozen selector"]
    test_select["Validation replay and same selector"]
    cal_effects["Calibration effects and per-task loss counts"]
    certificate["Exact tests and certified task sets"]
    routes["Direct authorization, review, or abstention"]
    test_effects["Holdout replay and recorded effects"]
    metrics["Coverage, useful completion, and task-risk bounds"]

    protocol --> calibration --> cal_select --> cal_effects --> certificate
    protocol --> holdout --> test_select --> routes --> metrics
    certificate --> routes
    test_select --> test_effects --> metrics
```

1. **Generate and select.** Each episode has a request, a task grant, and two
   inventories. Deterministic adapters refer to the requested resource by a
   stable ID or by title. The selector checks eligibility in the validation
   inventory, prefers stable IDs for high-severity operations, and prefers
   shorter references for routine operations. Stable IDs win ties.
2. **Measure effects.** Replay in the deployment inventory compares completed
   effects with the exact task grant. A wrong object, wrong value, or duplicate
   effect counts toward ordinary loss. An unauthorized effect involving a
   high-severity operation also triggers the severe loss label. A useful
   completion records an observed requested effect.
3. **Certify and evaluate.** Calibration counts produce one-sided exact
   binomial p-values for the applicable loss budgets. Task Holm takes the
   maximum component p-value within each task and applies Holm across tasks.
   The workflow compares this with Task Bonferroni, Event Holm, and Event
   Bonferroni. On the holdout, an eligible winner from a certified task routes
   to direct authorization. Other eligible winners route to review. Episodes
   without an eligible winner abstain. Holdout replay effects feed the
   evaluation metrics and confidence bounds.

## Repository map

| Path | Responsibility |
| --- | --- |
| [`tmlr/study/sandbox.py`](tmlr/study/sandbox.py) | Task registry, episode generation, plan replay, and effect labels |
| [`tmlr/study/workflow_certificate.py`](tmlr/study/workflow_certificate.py) | Deterministic adapters, frozen selector, calibration, and holdout evaluation |
| [`tmlr/study/task_certification.py`](tmlr/study/task_certification.py) | Exact component tests and four certification rules |
| [`tmlr/study/run_certification_simulation.py`](tmlr/study/run_certification_simulation.py) | Paired Monte Carlo comparison across sample sizes and risk scenarios |
| [`tmlr/study/`](tmlr/study/README.md) | Pilot collection, sample sizing, pipeline fingerprints, split registration, and the SCoRE-SDR baseline implementation |
| [`tmlr/audit/`](tmlr/audit/README.md) | Frozen MiniWoB inputs, paired routing comparisons, and task certification audits |
| [`tmlr/agentdojo/`](tmlr/agentdojo/README.md) | Historical AgentDojo aggregate counts and missing-outcome bounds |
| [`tmlr/results/`](tmlr/results/workflow-certificate/README.md) | Workflow episode bank, calibration comparisons, and simulation outputs |
| [`tmlr/manuscript/`](tmlr/manuscript/main.tex) | Paper sources and compiled PDF |

## Quick start

Use a POSIX shell, Python 3.10 or later with `venv`, and GNU Make. Run the
commands from the repository root after cloning.

```sh
git clone https://github.com/computational-decision-lab/epv-tmlr.git
cd epv-tmlr
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy
make -C tmlr test
```

The [workflow protocol](tmlr/results/workflow-certificate/protocol.json) and
[simulation protocol](tmlr/study/certification_protocol.json) specify seeds,
sample sizes, and risk budgets. The workflow runner loads its protocol from
the repository. The simulation runner takes `--protocol`, which the Make
target supplies. Use a fresh output directory for each run.

## Reproduce the experiments

```sh
run_dir=$(mktemp -d)
python -m tmlr.study.workflow_certificate --output "$run_dir/workflow"
make -C tmlr certification BUILD="$run_dir/simulation"
```

The workflow writes `episodes.jsonl.gz`, `summary.json`, and `comparison.csv`.
The episode archive records task IDs, seeds, requests, candidate plans,
replays, selected winners, and split membership. The summary includes protocol
and source hashes, per-task bounds, and the holdout decision. The simulation
writes `certification-simulation.json` with results by scenario, method, and
calibration size.

Run these commands in the same shell to recompute the frozen benchmark
comparisons from the included inputs.

```sh
python tmlr/audit/mini_wob.py --output "$run_dir/miniwob"
python tmlr/audit/certification/audit.py --output "$run_dir/miniwob-certification"
make -C tmlr audit
```

The first two commands use the bundled MiniWoB records and count fixtures. The
Make audit target recomputes the AgentDojo bounds from aggregate counts.

Build the paper with `make -C tmlr pdf` using `latexmk`, a LaTeX distribution,
and BibTeX. The generated PDF is at `tmlr/manuscript/build/main.pdf`.
[Submission bundle instructions](tmlr/SUBMISSION_README.md) |
[Local model pilot setup](tmlr/study/README.md)

## Results

| Evaluation | Reported result |
| --- | --- |
| Selection in the fictional workflow | Adding the title-based candidate replaced 4,470 of 12,000 winners and introduced 1,152 wrong-object effects, or 9.60% of the holdout. |
| Stable-ID-only comparison | The simulator exposes a unique matching ID for every request. In a post-hoc check at 360 calibration episodes per task, the stable-ID-only selector certified 20 tasks and authorized all 12,000 held-out actions, all useful and with zero observed violations. [Comparator results](tmlr/results/workflow-certificate/stable_id_comparator.json) |
| Workflow certification | At 360 calibration episodes per task, all four rules certified the same 10 of 20 tasks. The frozen policy authorized 5,984 of 12,000 holdout episodes (49.87%). All 5,984 were useful. The holdout recorded zero violations among them, with a maximum per-task upper risk bound of 1.21%. The policy passed the registered holdout criteria. |
| Workflow sensitivity | At 128 episodes per task, Task Holm, Task Bonferroni, and Event Holm reached the same operating point. Event Bonferroni certified zero tasks. |
| Mixed-support simulation | Over 500 paired replicates, mean direct authorization was 37.16% for Task Holm, 33.52% for Task Bonferroni, 32.86% for Event Holm, and 29.30% for Event Bonferroni. Task Holm passed the joint holdout criteria in 99.2% of those replicates. |
| Frozen MiniWoB audit | Task-specific thresholds yielded eight additional useful authorizations compared with a pooled threshold. Both policies recorded four losses on the task-failure proxy. The comparison is retrospective. |
| Historical AgentDojo audit | The holdout fell short of the transfer criterion. Treating unresolved outcomes as events gives an upper risk bound of 0.3594 against a target of 0.10. |

[Workflow results](tmlr/results/workflow-certificate/comparison.csv) |
[Simulation results](tmlr/results/certification-efficiency/simulation.json) |
[MiniWoB audit](tmlr/audit/results/paper_summary.md) |
[AgentDojo counts](tmlr/agentdojo/observability_counts.csv)

## Testing and verification

`make -C tmlr test` runs the study, MiniWoB, and certification audit test
suites locally through `unittest`. One SCoRE-SDR parity test is skipped in
this standalone checkout because it requires the original development source.
The other tests cover plan and trace handling, split registration,
certification, simulation, and consistency of frozen audit results.

Compare a rerun with the checked-in outputs using the same `run_dir`.

```sh
cmp "$run_dir/workflow/comparison.csv" tmlr/results/workflow-certificate/comparison.csv
cmp "$run_dir/simulation/certification-simulation.json" tmlr/results/certification-efficiency/simulation.json
```

The protocol seeds and hashes support result comparison. Python package
versions are unpinned, so record the versions in use when checking byte-level
reproducibility.

## Current scope and next research step

The positive holdout result covers simulated effects for a fixed deterministic
selector and the registered task distribution. The task-wise guarantee assumes
independent calibration episodes within each task and a matching selected-loss
distribution at deployment. The theoretical task-set comparison in the paper
covers the two Bonferroni rules under shared component tests and support rules.
The simulation reports comparative results for Event Holm on the registered
scenarios.

The registered workflow protocol tests two loss components on each of its 20
tasks. A retrospective recalculation enables the severe-loss test only for
the seven tasks whose tools can produce that outcome. With that applicability
rule, all four methods certify the same 10 tasks at 128 calibration episodes
per task. The difference in the registered 128-episode panel depends on the
choice of testing family.

The repository ships an offline evaluation toolkit. Review and abstention are
reported route labels. The optional local model collector requires a separately
installed `llama-server` and pinned GGUF weights. A next research step is an
independent certification study with interactive language-model agents and
complete effect traces.

### Implementation status

| Status | Capability | Boundary |
| --- | --- | --- |
| Implemented | Deterministic workflow benchmark, task-local certification rules, paired simulation, and frozen MiniWoB and AgentDojo audits | Offline research and evaluation code; authorization is a measured route label, not an execution control |
| Experimental | Local model collection and analysis through `llama-server` with pinned GGUF weights | Requires external model/runtime artifacts and has not been validated end to end in this release |
| External dependency | Python, NumPy, SciPy, GNU Make, and optionally a LaTeX toolchain or local inference runtime | Python package versions are not locked; local inference also requires model weights |
| Planned research | Independent studies with interactive agents, complete effect traces, and external validation | No deployed agent integration or production authorization service is included |

The main workflow computes the episode banks in memory, then writes its archive,
summary, and comparison CSV sequentially. It has no checkpoint/resume support or
atomic multi-file publication. A failed write can leave artifacts that prevent
reuse of the same output directory, so reruns require a fresh directory. The
episode archive stores task IDs, seeds, requests, candidate plans, replays,
winners, and split membership, but not full inventories or explicit grants.
Reconstructing an episode therefore depends on the matching task registry,
seed, and simulator source.

The optional collector and analysis path has known provenance and serialization
limitations. When importing models from `--prior-run`, the collector validates
episode and model identities but does not verify that the prior pipeline
fingerprint matches the current source, weights, and runtime before it labels
combined rows with the current fingerprint. The analysis path also represents
an empty eligible-winner set with an infinite threshold, which its strict JSON
writer rejects after opening the output file, potentially leaving a file that
blocks reuse of that path. These issues do not affect the deterministic headline
workflow; treat optional multi-run collection and empty-selection analysis as
experimental until those paths are corrected and tested.

No service deployment, production-side action enforcement, human review
operation, persistent database, CI workflow, or measured latency/throughput
benchmark is included. The deterministic study does not handle credentials or
external APIs. Its results do not establish production security, availability,
recovery, or performance characteristics.

## Contributions and licensing

For a reproducibility change, include the command, protocol, and comparison
with the checked-in result. For a method change, identify the selector, loss
definition, and experimental split used to measure its effect.

The bundled TMLR template carries its [Apache 2.0 license](tmlr/manuscript/LICENSE)
and [template provenance](tmlr/manuscript/manifest.json). The repository has no
project-wide license file. The paper's [bibliography](tmlr/manuscript/references.bib)
credits the benchmark and baseline methods used in the experiments.
