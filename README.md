# AIM Knowledge Engine

[![CI](https://github.com/boyanilu/AIM-Knowledge-Engine/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/boyanilu/AIM-Knowledge-Engine/actions/workflows/ci.yml)

AIM Knowledge Engine indexes documents and retrieves source passages for
[AIM Knowledge Base](https://github.com/boyanilu/AIM-Knowledge-Base).
It splits text into chunks, links events through shared entities and returns
the original evidence for each match. Local storage uses SQLite and LanceDB.

[Python API](api.md) · [AIM compatibility](docs/aim-compatibility.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Before upgrading, check [index migrations and rollback](docs/aim-compatibility.md#upgrading-from-002)
and the [OceanBase version requirements](docs/oceanbase.md).

## Quick start

Use Python 3.11 or later. From a fresh checkout, install the package with uv.

```sh
uv venv --python 3.12
uv pip install .
uv pip check
uv run --no-sync python -c "import aimlab.sag as sag; print(sag.__version__, sag.__file__)"
```

The [first example](examples/01_quickstart.py) indexes a [sample article](examples/sample_article.md)
and asks who led Acme's seed round. Set `OPENAI_API_KEY`, `LLM_MODEL` and
`EMBEDDING_MODEL` for a service that supports both models. Set `OPENAI_BASE_URL`
for a custom endpoint. The example calls that service and writes to `./.zleap/`.

```sh
uv run --no-sync python examples/01_quickstart.py
```

Choose [extras](pyproject.toml) for your deployment. For example, install `".[postgres]"`
for PostgreSQL, `".[mysql]"` for MySQL or OceanBase, `".[es]"` for Elasticsearch
and `".[multimodal]"` for DashScope.

## Repository map

| Task | Start here |
| --- | --- |
| Configure and run the engine | [EngineConfig](src/aimlab/sag/config.py), [DataEngine](src/aimlab/sag/engine.py) |
| Parse, chunk, index and extract | [Pipeline](src/aimlab/sag/pipeline/), [implementations](src/aimlab/sag/modules/) |
| Resume writes and read evidence | [Operations](src/aimlab/sag/operations.py), [readers](src/aimlab/sag/readers/), [partitions](src/aimlab/sag/partitions.py) |
| Trace a search | [Profiles](src/aimlab/sag/modules/search/profiles.py), [execution](src/aimlab/sag/modules/search/), [image index](src/aimlab/sag/multimodal/) |
| Change a backend | [Storage](src/aimlab/sag/core/storage/), [schema](src/aimlab/sag/db/) |
| Verify a change | [Tests](tests/), [package check](scripts/check_install.py), [CI](.github/workflows/ci.yml) |

## License

Derived from [zleap-sag 0.15.0](https://pypi.org/project/zleap-sag/0.15.0/#files).
See the [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
