# Remote branch cleanup (2026-08-31)

This cleanup preserves experiment provenance while reducing stale remote
branch clutter.

## Policy

1. Merge the two missing resident Level-0 evidence tips into `main` without
   changing operator source.
2. Record every remote `codex/*` tip before deletion.
3. Delete only branches whose exact tip is an ancestor of the updated `main`.
4. Retain all unmerged branches, including rejected experiments, boundary
   audits, and evidence that has not yet been integrated.

Fourteen remote branches satisfy the deletion rule.  Twenty-one unmerged
branches remain.  `remote-branches-before.tsv` records full commit IDs and is
the recovery index.

To recreate a deleted branch from this clone or another object-complete clone:

```bash
git branch codex/<name> <full-commit-id>
git push origin codex/<name>
```

No submission archive, generated build output, or profiler dump is added by
this cleanup.
