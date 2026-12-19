#!/usr/bin/env bash
set -euo pipefail

readonly qualification_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
readonly package_dir="$(CDPATH= cd -- "$qualification_dir/../../.." && pwd)"
readonly repository_dir="$(CDPATH= cd -- "$package_dir/../.." && pwd)"
readonly compose_file="$qualification_dir/compose.yaml"
readonly project_name="zleap-sag-qualification-${PPID}-$$"
readonly qualification_python="${SAG_QUALIFICATION_PYTHON:-$repository_dir/.venv/bin/python}"
readonly -a compose=(docker compose --project-name "$project_name" --file "$compose_file")

cleanup() {
  "${compose[@]}" unpause postgres elasticsearch >/dev/null 2>&1 || true
  "${compose[@]}" down --volumes --remove-orphans
}
trap cleanup EXIT

if [[ ! -x "$qualification_python" ]]; then
  echo "SAG qualification Python is not executable: $qualification_python" >&2
  exit 1
fi

docker info >/dev/null
echo "Starting isolated SAG qualification project: $project_name"
"${compose[@]}" up --detach --wait --wait-timeout 240 postgres elasticsearch
"${compose[@]}" run --rm elasticsearch-init
postgres_container="$("${compose[@]}" ps --quiet postgres)"
elasticsearch_container="$("${compose[@]}" ps --quiet elasticsearch)"

postgres_endpoint="$("${compose[@]}" port postgres 5432)"
elasticsearch_endpoint="$("${compose[@]}" port elasticsearch 9200)"
postgres_port="${postgres_endpoint##*:}"
elasticsearch_port="${elasticsearch_endpoint##*:}"

export SAG_TEST_POSTGRES_URL="postgresql://zleap_sag_runtime:SagPgRuntimeQualification_2026_A1b2C3d4@127.0.0.1:${postgres_port}/zleap_sag"
export SAG_TEST_POSTGRES_MIGRATOR_URL="postgresql://zleap_sag_migrator:SagPgMigratorQualification_2026_A1b2C3d4@127.0.0.1:${postgres_port}/zleap_sag"
export SAG_TEST_ELASTICSEARCH_URL="http://127.0.0.1:${elasticsearch_port}"
export SAG_TEST_ELASTICSEARCH_USERNAME="zleap_sag_runtime"
export SAG_TEST_ELASTICSEARCH_PASSWORD="SagEsRuntimeQualification_2026_A1b2C3d4"
export SAG_TEST_ELASTICSEARCH_MIGRATOR_USERNAME="zleap_sag_migrator"
export SAG_TEST_ELASTICSEARCH_MIGRATOR_PASSWORD="SagEsMigratorQualification_2026_A1b2C3d4"
export SAG_TEST_ELASTICSEARCH_ADMIN_PASSWORD="ElasticQualificationAdmin_2026_A1b2C3d4"
export SAG_TEST_EMBEDDING_DIMENSIONS="32"
export SAG_QUALIFICATION_POSTGRES_CONTAINER="$postgres_container"
export SAG_QUALIFICATION_ELASTICSEARCH_CONTAINER="$elasticsearch_container"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONPATH="$package_dir/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$package_dir"
"$qualification_python" -m pytest \
  tests/integration/test_postgres_elasticsearch_production.py \
  "$@" \
  --verbose \
  --capture=no \
  --tb=short
