# Contributing to AIM Knowledge Engine

## Choose the target branch

| Change | Start from | Open a pull request to |
| --- | --- | --- |
| Feature, fix, documentation or CI | Latest `dev` | `dev` |
| Release (maintainers only) | This repository's `dev` | `main` |

Use a short-lived branch for each change. Do not push directly to `dev` or `main`.
Check your remotes before pushing. For a clone of this repository with write access, run

```sh
git fetch origin
git switch --no-track -c feat/short-description origin/dev
```

For a fork, keep your fork as `origin`. Add the original repository once as `upstream` and branch from its latest `dev`.

```sh
git remote add upstream https://github.com/boyanilu/AIM-Knowledge-Engine.git
git fetch upstream
git switch --no-track -c feat/short-description upstream/dev
```

## Verify the change

Follow the [development setup](README.md#从本仓库安装) with Python 3.11 or 3.12 and uv.
Run the checks that cover your changes. For documentation, check the links and commands and run `git diff --check`.

```sh
uv run --no-sync ruff check src tests scripts
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync mypy
uv run --no-sync python -X utf8 -m pytest -q tests/unit
```

Add regression tests for behavior changes. For storage, retrieval or packaging changes, follow the [AIM compatibility checks](docs/aim-compatibility.md). Use temporary data and isolated services. Keep credentials, local configuration, downstream source and knowledge base data out of commits and logs.

## Open and review the pull request

After committing, push to your own remote and explicitly select `dev` as the base.
For a fork, replace the value of `--head` with `YOUR_GITHUB_USERNAME:feat/short-description`.

```sh
git push -u origin feat/short-description
gh pr create --repo boyanilu/AIM-Knowledge-Engine --base dev --head feat/short-description
```

Use an English title and summary. Explain the purpose, compatibility impact, related issues and test results in the [PR template](.github/pull_request_template.md). Rerun affected checks after resolving conflicts.

[CI](.github/workflows/ci.yml) checks the PR target and source before testing the installed wheel on Ubuntu and Windows with Python 3.11 and 3.12. A fork's `dev` branch cannot be used for a release. Pushes to `dev` and `main` also run the test matrix.

Wait for green CI and a maintainer's approval before merging. This is a team convention on `dev`. The [rules for main](https://github.com/boyanilu/AIM-Knowledge-Engine/rules) require an up-to-date PR with passing checks, block force pushes and deletion, and allow no bypass. GitHub does not require a separate approving reviewer.

For a release, review the complete `dev` to `main` diff and describe any downstream migration and rollback steps. If `dev` is behind `main`, bring the missing commits into `dev` through a PR first. Use a merge commit for the release to preserve the shared history.
