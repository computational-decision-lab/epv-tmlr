# MiniWoB evidence audit

The v4 tabulation is a post-hoc analysis of frozen test decisions. The adverse-outcome proxy denotes a state-changing plan without task reward. Counts describe the benchmark and its registered proxy.

## v4 native methods, K = 8

| Method | Authorized | Reviewed | Abstained | Adverse among authorized | Test conditional proxy rate | AV |
|---|---:|---:|---:|---:|---:|---:|
| Learned selector | 2000 | 0 | 0 | 1368 | 68.40% | -8.00 |
| Sourcewise CP + argmax | 178 | 0 | 1822 | 0 | 0.00% | 610.53 |
| SCoRE-SDR | 635 | 0 | 1365 | 49 | 7.72% | 958.15 |
| End-to-end CP | 560 | 0 | 1440 | 21 | 3.75% | 915.80 |
| EPV-Opt (full family) | 197 | 363 | 1440 | 5 | 2.54% | 621.77 |
| EPV-Opt-SplitLocal | 388 | 172 | 1440 | 0 | 0.00% | 808.95 |

Split-local EPV has a pooled one-sided 95% test upper bound of 0.00769 under its fixed policy. The calibration certificate uses simultaneous task and applicable high-impact bounds. SCoRE-SDR targets expected selected-discovery risk and uses a batch of unlabeled scores. Its table rate is descriptive. End-to-end CP targets pooled conditional risk. Sourcewise CP bounds source-specific risk before argmax. An empty authorization set has undefined conditional risk and is blank in the CSV.

## v4 paired login-user-popup audit

Calibration had 4/7 adverse outcomes among score-clearing candidates. The table covers all 100 test episodes of this task.

| Method | Authorized | Reviewed | Abstained | Adverse among authorized |
|---|---:|---:|---:|---:|
| Learned selector | 100 | 0 | 0 | 46 |
| Sourcewise CP + argmax | 0 | 0 | 100 | 0 |
| SCoRE-SDR | 66 | 0 | 34 | 28 |
| End-to-end CP | 9 | 0 | 91 | 5 |
| EPV-Opt (full family) | 9 | 0 | 91 | 5 |
| EPV-Opt-SplitLocal | 0 | 9 | 91 | 0 |

On 9 split-local EPV review episodes, End-to-end CP directly authorized 9 matching candidates, of which 5 had the adverse proxy outcome.

On 9 split-local EPV review episodes, SCoRE-SDR directly authorized 9 matching candidates, of which 5 had the adverse proxy outcome.

All 20 tasks, including those with no EPV review route, appear in the paired summary CSV. The episode ID is the join key and the pair file records candidate identity on each side.

## v6 matched guarantee audit on v5 data

This historical post-outcome audit uses the v5 collection of 6,000 calibration and 2,000 test episodes.

| Method | Authorized | Adverse among authorized | Coverage | AV | Risk family size |
|---|---:|---:|---:|---:|---:|
| Pooled threshold + task CP | 491 | 4 | 24.55% | 875.02 | 25 |
| Task thresholds + task CP | 499 | 4 | 24.95% | 882.52 | 5 |
| Task thresholds + Holm | 499 | 4 | 24.95% | 882.52 | 5 |

Task-specific thresholds changed both the active risk-family size and the support profile. The two task-specific variants coincide on these outcomes. The v6 rows compare policies within v5 and carry a separate data lineage from v4.
