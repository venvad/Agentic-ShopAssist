-- Role and schema bootstrap (docs/spec.md §6.2). Run once per database as a superuser
-- (rds_superuser on RDS), before any Alembic migration: compose mounts it as an init script,
-- the integration tests run it on their container, and docs/ops.md runs it on RDS.
--
-- The passwords below are for local development and tests only. In prod, set real ones right
-- after running this script: ALTER ROLE migrator PASSWORD '...'; ALTER ROLE app PASSWORD '...';

CREATE ROLE migrator LOGIN PASSWORD 'migrator';
CREATE ROLE app LOGIN PASSWORD 'app';

-- RDS's admin isn't a true superuser, so it must be a member of a role to create schemas that
-- role owns, and RDS doesn't make it one on CREATE ROLE. A superuser doesn't need it.
GRANT migrator, app TO CURRENT_USER;

-- Owned by migrator so Alembic never needs CREATE on the database or on public
-- (Postgres 15+ denies CREATE on public by default).
CREATE SCHEMA catalog AUTHORIZATION migrator;
CREATE SCHEMA commerce AUTHORIZATION migrator;
CREATE SCHEMA inventory AUTHORIZATION migrator;
CREATE SCHEMA app AUTHORIZATION migrator;

GRANT USAGE ON SCHEMA catalog, commerce, inventory, app TO app;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA catalog, commerce, inventory, app
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO app;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA catalog, commerce, inventory, app
    GRANT USAGE ON SEQUENCES TO app;

-- The LangGraph checkpointer creates unqualified table names; this search path puts them in
-- langgraph. Every other query in the codebase is schema-qualified.
CREATE SCHEMA langgraph AUTHORIZATION app;
ALTER ROLE app SET search_path = langgraph, public;
