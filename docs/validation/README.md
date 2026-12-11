# Validation

This directory documents reproducible validation entry points. It does not
contain machine-bound reports, performance records, checkpoints, private data
paths or stored claims that the current revision has passed production tests.

- [Default configurations](DEFAULT_CONFIGS.md) lists the three model recipes
  and their strict-loading commands.
- [Testing](TESTING.md) lists the offline regression commands and their scope.

A new numerical comparison must record the exact source revisions, complete
runtime manifest, initial checkpoint provenance, data order, random state and
raw artifacts. Compare like-for-like model, optimizer, scheduler and batch
settings. Missing inputs or incomplete tensor coverage are not a pass.

Historical numerical or timing results must not be presented as results for a
new revision. In particular, records from a predecessor runtime do not establish
a new result for `uni`.
