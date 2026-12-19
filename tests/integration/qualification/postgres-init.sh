#!/bin/sh
set -eu

psql \
  --no-psqlrc \
  --username "$POSTGRES_USER" \
  --dbname postgres \
  --set=ON_ERROR_STOP=1 \
  <<'SQL'
CREATE ROLE zleap_sag_runtime
  LOGIN PASSWORD 'SagPgRuntimeQualification_2026_A1b2C3d4'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
CREATE ROLE zleap_sag_migrator
  LOGIN PASSWORD 'SagPgMigratorQualification_2026_A1b2C3d4'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
CREATE DATABASE zleap_sag
  OWNER zleap_sag_migrator
  ENCODING 'UTF8'
  TEMPLATE template0;
REVOKE ALL ON DATABASE zleap_sag FROM PUBLIC;
GRANT CONNECT ON DATABASE zleap_sag TO zleap_sag_runtime;
\connect zleap_sag
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO zleap_sag_runtime;
SQL
