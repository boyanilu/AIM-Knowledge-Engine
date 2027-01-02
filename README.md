# AIM Knowledge Engine

[![CI](https://github.com/boyanilu/AIM-Knowledge-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/boyanilu/AIM-Knowledge-Engine/actions/workflows/ci.yml)

AIM Knowledge Engine indexes documents and retrieves source passages for
[AIM Knowledge Base](https://github.com/boyanilu/AIM-Knowledge-Base).
It splits text into chunks, links events through shared entities and returns
the original evidence for each match. Local storage uses SQLite and LanceDB.

[Python API](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/api.md) · [AIM compatibility](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/docs/aim-compatibility.md) · [Contributing](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/CHANGELOG.md)

Before upgrading, check [index migrations and rollback](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/docs/aim-compatibility.md#upgrading-from-002)
and the [OceanBase version requirements](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/docs/oceanbase.md).

## Quick start

Use Python 3.11 or later. To install a published release from PyPI, run

```sh
python -m pip install aimlab-sag
python -c "import aimlab.sag as sag; print(sag.__version__)"
```

Choose [extras](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/pyproject.toml) for your deployment. For example, install
`"aimlab-sag[postgres]"` for PostgreSQL, `"aimlab-sag[mysql]"` for MySQL or
OceanBase, `"aimlab-sag[es]"` for Elasticsearch and `"aimlab-sag[multimodal]"`
for DashScope. The [SQL provider guide](api.md#server-databases) covers DM8
and openGauss with LanceDB and OceanBase with native vectors.
See the [search backend guide](docs/search-backends.md) for ParadeDB
(`postgres` extra) and Milvus, Qdrant and Infinity (`remote` extra) in
this checkout. Each supports dense, lexical and image retrieval.

### Run the example from source

From a fresh [checkout](https://github.com/boyanilu/AIM-Knowledge-Engine), install the local package with uv.

```sh
uv venv --python 3.12
uv pip install .
uv pip check
uv run --no-sync python -c "import aimlab.sag as sag; print(sag.__version__, sag.__file__)"
```

The [first example](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/examples/01_quickstart.py) indexes a [sample article](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/examples/sample_article.md)
and asks who led Acme's seed round. Set `OPENAI_API_KEY`, `LLM_MODEL` and
`EMBEDDING_MODEL` for a service that supports both models. Set `OPENAI_BASE_URL`
for a custom endpoint. The example calls that service and writes to `./.zleap/`.

```sh
uv run --no-sync python examples/01_quickstart.py
```

## Repository map

| Task | Start here |
| --- | --- |
| Configure and run the engine | [EngineConfig](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/src/aimlab/sag/config.py), [DataEngine](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/src/aimlab/sag/engine.py) |
| Parse, chunk, index and extract | [Pipeline](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/pipeline), [implementations](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/modules) |
| Resume writes and read evidence | [Operations](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/src/aimlab/sag/operations.py), [readers](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/readers), [partitions](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/src/aimlab/sag/partitions.py) |
| Trace a search | [Profiles](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/src/aimlab/sag/modules/search/profiles.py), [execution](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/modules/search), [image index](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/multimodal) |
| Change a backend | [Storage](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/core/storage), [schema](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/src/aimlab/sag/db) |
| Verify a change | [Tests](https://github.com/boyanilu/AIM-Knowledge-Engine/tree/main/tests), [package check](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/scripts/check_install.py), [CI](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/.github/workflows/ci.yml) |

## License

Derived from [zleap-sag 0.15.0](https://pypi.org/project/zleap-sag/0.15.0/#files).
See the [MIT license](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/LICENSE) and [third-party notices](https://github.com/boyanilu/AIM-Knowledge-Engine/blob/main/THIRD_PARTY_NOTICES.md).
