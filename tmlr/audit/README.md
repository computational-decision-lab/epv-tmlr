# MiniWoB audit

Run the audit from a fresh directory with Python 3.10 or later. It uses the standard library.

```sh
python3 mini_wob.py --output /tmp/epv-mini-wob-audit
python3 -B -m unittest discover -s . -p 'test_mini_wob.py'
```

`inputs/manifest.json` records the SHA256 lineage. `v4_decisions.csv.gz` retains episode, task, candidate ID, candidate count, method, route and the two binary proxy labels. Episode keys are mapped one-to-one to sequential IDs. Free text, action plans, seeds and model scores are excluded. The immutable inputs can also be reconstructed from their Git blobs with `python3 mini_wob.py --from-git REPO` in the original repository.

`results/v4_all_task_routes.csv` enumerates 20 tasks, six methods and four candidate counts. Its pooled counterpart validates recomputed counts against the frozen metrics file. Authorization value is inherited from the original frozen utility calculation. The paired files use the exact same episode on each side and distinguish a baseline authorizing any candidate from authorizing the candidate EPV routed to review.

The MiniWoB adverse label is a task-failure proxy. The v4 tabulation is a post-hoc analysis of frozen test outcomes. Conditional proxy risk is undefined for an empty authorization set. The CSV represents this with a blank.

The v6 files preserve a historical post-outcome analysis on the separate v5 collection. They are reproduced as frozen summary files. Their underlying candidate data are outside this audit bundle.

Run `python3 mini_wob.py --latex-appendix PATH` to recreate the manuscript's task table directly from the audit.
