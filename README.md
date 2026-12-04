# Prediction Is Not Permission

TMLR manuscript and reproducibility code for *Statistical Execution Authority
for AI Agents*.

- [Manuscript PDF](tmlr/manuscript/main.pdf) and [LaTeX source](tmlr/manuscript/main.tex)
- [Reproduction instructions](tmlr/SUBMISSION_README.md)
- [Workflow benchmark](tmlr/results/workflow-certificate/README.md)
- [Frozen MiniWoB audit](tmlr/audit/README.md) and [historical AgentDojo audit](tmlr/agentdojo/README.md)

Run the tests and historical AgentDojo bound audit from the repository root
with Python 3.10 or later, NumPy, and SciPy.

```sh
make -C tmlr test
make -C tmlr audit
```

Build the manuscript with `make -C tmlr pdf` using `latexmk`, LaTeX, and BibTeX.
