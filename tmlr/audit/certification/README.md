# Frozen certification-rule audit

This directory contains a post-hoc audit of immutable MiniWoB v4 and v5
collections from Git HEAD. audit.py imports only SHA-256-verified original
CSV/JSON blobs and reduces them to task-level calibration and test counts. It
does not generate proposals, inspect hidden data to choose a rule, or rerun a model.

The four rules are event-wise Bonferroni exact one-sided binomial tests,
event-wise Holm exact tests, task-wise intersection-union Bonferroni tests,
and task-wise intersection-union Holm tests.

The v4 panel reproduces the registered split-local EPV certificate. The v5
task-threshold panel reproduces the registered taskwise Bonferroni/Holm
comparison. All task counts, candidate IDs, score joins and legacy routes are
checked before the rule comparison.

The clearest matched comparison is v5 at K=8. The pooled threshold certifies 5
tasks and authorizes 491 of 2,000 test episodes with 4 adverse proxy outcomes.
The registered task-specific threshold certifies the same 5 tasks and
authorizes 499, with the same 4 adverse proxy outcomes. Its test conditional
proxy rate is 0.008016 versus 0.008147 for the pooled threshold, and its
authorization value is 882.52 versus 875.02. Holm produces the same decisions
as Bonferroni on this frozen panel.

These numbers establish a fixed-data coverage and utility advantage for the
task-specific threshold policy under the registered task-local proxy
semantics. They do not establish universal superiority, real-world security,
or a new independent confirmation. The threshold family and test outcomes were
registered before their respective v5 collection, and this audit must remain
described as post-hoc verification of the frozen protocol.

Reproduce with:

    python3 audit/certification/audit.py --fixture audit/certification/frozen_counts.json --output /tmp/tmlr-certification-audit

This command uses the included minimized counts. In the original development
repository, `--from-git REPOSITORY` additionally re-extracts and verifies the
source artifacts from Git history.
