# Contributing to AIM Knowledge Engine

## Environment

Use Python 3.11 or 3.12 and uv. Run these commands from a fresh engine worktree.

```sh
uv venv --python 3.12
uv pip install -e ".[dev]"
uv pip check
```

## Checks

Run the checks that cover your change. Add a regression test for each behavior change.

| Area | Checks |
| --- | --- |
| Documentation | Verify links, examples and commands. Run `git diff --check`. |
| Python | Run `uv run --no-sync ruff check src tests scripts`, `uv run --no-sync ruff format --check src tests scripts` and `uv run --no-sync mypy`. |
| Engine behavior | Run the affected tests or `uv run --no-sync python -X utf8 -m pytest -q tests/unit` for the unit suite. |
| Packaging, storage or retrieval | Follow the [AIM compatibility checks](docs/aim-compatibility.md). [CI](.github/workflows/ci.yml) tests the installed wheel on Linux and Windows. |

Use disposable storage. Integration tests can read `.env`. For offline runs set
`PYTHON_DOTENV_DISABLED=1` and clear inherited model and external service settings.

## Pull requests

- Branch from the latest `dev` of [AIM Knowledge Engine](https://github.com/boyanilu/AIM-Knowledge-Engine) and target `dev`. Verify the remote and diff before pushing. Contributors using a fork push to their fork.
- Use an English title and [summary](.github/pull_request_template.md). Include compatibility impact, test results and any skipped checks. Keep local configuration, credentials, data and downstream code out of commits.
- Rerun affected checks after resolving conflicts. Wait for passing CI and maintainer approval. If CI job names or the matrix change, check the [required checks](https://github.com/boyanilu/AIM-Knowledge-Engine/rules).
- Only maintainers open release PRs from this repository's `dev` to `main`. Review the full diff, document migration and rollback, and use a merge commit. Never push directly to either branch.

## Release to PyPI

The [Python distribution workflow](.github/workflows/publish.yml) builds a wheel
from the source distribution, checks both files with Twine and exercises a clean
wheel installation. Pull requests and **Run workflow** only produce a GitHub
artifact named `distributions`. Merging to `main` or pushing a tag does not upload
anything to PyPI.

Before the first release, configure a [pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for `aimlab-sag` on PyPI. Use owner `boyanilu`, repository `AIM-Knowledge-Engine`,
workflow filename `publish.yml` and environment `pypi`. Keep the GitHub environment
restricted to version tags (`v*.*.*`) and require maintainer approval. The publish
job uses OIDC and needs no stored PyPI token.

1. Update [the version](src/aimlab/sag/__about__.py) and [changelog](CHANGELOG.md)
   on a branch off `dev`. Follow the PR process above.
2. After the release PR merges and CI passes, run the workflow manually on
   `main`. Inspect the two distributions and SHA-256 values in the build log.
3. When ready to publish, create a stable GitHub Release tagged `vX.Y.Z` at
   the reviewed merge commit. The tag must match the package version and point
   to a commit on the first-parent history of `main`.
4. Check the release run's commit and artifacts before approving the `pypi`
   deployment. The publish job uploads those files without rebuilding them.
   Verify the version and file hashes on PyPI and install the release in a
   clean environment. Updating AIM's [dependency pins](docs/aim-compatibility.md)
   is a separate change.
