#!/bin/sh
set -eu

readonly base_url="http://elasticsearch:9200"
readonly auth_file="$(mktemp /tmp/sag-es-qualification-auth.XXXXXX)"
trap 'rm -f "$auth_file"' EXIT
printf 'user = "elastic:%s"\n' "$ELASTIC_ADMIN_PASSWORD" >"$auth_file"

curl --config "$auth_file" --fail --silent --show-error \
  --header 'Content-Type: application/json' \
  --request PUT \
  --data-binary '{"cluster":["monitor"],"indices":[{"names":["entity_vectors","event_vectors_wide","event_entity_vectors","source_chunks"],"privileges":["read","write","view_index_metadata","monitor","maintenance"]}]}' \
  "$base_url/_security/role/zleap_sag_runtime" >/dev/null

curl --config "$auth_file" --fail --silent --show-error \
  --header 'Content-Type: application/json' \
  --request PUT \
  --data-binary '{"cluster":["monitor"],"indices":[{"names":["entity_vectors","event_vectors_wide","event_entity_vectors","source_chunks"],"privileges":["manage","read","write","view_index_metadata","monitor"]}]}' \
  "$base_url/_security/role/zleap_sag_migrator" >/dev/null

printf '{"password":"%s","roles":["zleap_sag_runtime"]}' "$SAG_ES_RUNTIME_PASSWORD" | \
  curl --config "$auth_file" --fail --silent --show-error \
    --header 'Content-Type: application/json' \
    --request PUT \
    --data-binary @- \
    "$base_url/_security/user/zleap_sag_runtime" >/dev/null

printf '{"password":"%s","roles":["zleap_sag_migrator"]}' "$SAG_ES_MIGRATOR_PASSWORD" | \
  curl --config "$auth_file" --fail --silent --show-error \
    --header 'Content-Type: application/json' \
    --request PUT \
    --data-binary @- \
    "$base_url/_security/user/zleap_sag_migrator" >/dev/null
