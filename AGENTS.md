# AIM Knowledge Engine agent guide

Follow the [setup instructions](CONTRIBUTING.md#environment) and [pull request rules](CONTRIBUTING.md#pull-requests).
See the [repository map](README.md#repository-map) for code locations.

## Worktrees

Use `git worktree list` to find the task's linked checkout. For joint AIM changes,
run `python scripts/pair_worktree.py --check` in the Knowledge Base worktree.
Edit only the reported sibling worktrees on the same feature branch.
Leave both primary checkouts untouched.

## Project boundaries

- Check [AIM compatibility](docs/aim-compatibility.md) before changing imports, storage, retrieval or packaging. AIM also imports internal modules.
- Update the [Python API](api.md) when public behavior changes. Keep the version in [`__about__.py`](src/aimlab/sag/__about__.py).
- Preserve [third-party notices](THIRD_PARTY_NOTICES.md), bundled resources and the archive name `PKG-INFO.upstream`.

## Checks

Run the [affected checks](CONTRIBUTING.md#checks) with temporary data and local model stubs.
Use external services only when explicitly designated for testing. Keep live libraries untouched.
