# TMLR Submission Materials

This archive contains the anonymous manuscript source and PDF, the task-local
certification implementation, the frozen MiniWoB audit, the historical
AgentDojo observability audit, and the registered workflow and simulation
results used in the paper.

## Main Results

The primary workflow panel uses 360 calibration episodes per task and an
independent 12,000-episode holdout. Task Holm certifies 10 of 20 tasks and
authorizes 5,984 useful holdout actions with zero observed consequence
violations. In the same controlled benchmark, adding the title-based candidate
changes 4,470 selected winners and produces 1,152 wrong-object effects. The
registered 128-episode sensitivity panel reaches the certified operating point
with Task Holm, Task Bonferroni and Event Holm. The mixed-support simulation
compares all four multiplicity rules over 500 paired replicates per scenario.

## Reproduction

Run from the archive root with Python 3.10+, NumPy, SciPy, LaTeX, and BibTeX.

```sh
make test
make audit
python3 audit/certification/audit.py \
  --fixture audit/certification/frozen_counts.json \
  --output /tmp/tmlr-certification-audit
python3 -m study.workflow_certificate --output /tmp/tmlr-workflow-replay
make certification BUILD=/tmp/tmlr-certification-run
(cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -outdir=/tmp/tmlr-build main.tex)
```

The workflow and simulation commands require a new output directory. The
certification simulation writes one JSON result containing its protocol,
source hashes, scenario summaries, and boundary-null diagnostics.
