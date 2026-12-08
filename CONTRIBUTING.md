# Contributing

Open an issue before proposing changes that alter the clinical schema, outcome
definition, landmark construction, checkpoint selection, or primary metrics.
These changes can affect comparability with the reported ReVisit-AD results.

For code changes:

1. Create a focused branch.
2. Keep participant data, prediction bundles, and model checkpoints out of Git.
3. Run `python scripts/verify_install.py`.
4. Run `python -m unittest discover -s tests -v`.
5. Confirm that all command-line entry points still provide `--help`.

By contributing, you agree that your contribution is licensed under the
Apache License, Version 2.0.

