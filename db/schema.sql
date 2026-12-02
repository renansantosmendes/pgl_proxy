-- Schema and tables used to gate access to the proxy: only students whose
-- registration_number is present here, and marked active, may call
-- /v1/chat/completions, and only up to the per-registration_number rate
-- limit.
--
-- Columns on pgl_proxy.students beyond registration_number/id/is_active/
-- last_modified mirror the roster export from the PUC Canvas "People" page
-- (Nome, ID de Login, ID do SIS, Seção, Papel).
--
-- Safe to run more than once (every statement is idempotent and does not
-- drop existing tables/rows).

CREATE SCHEMA IF NOT EXISTS pgl_proxy;

CREATE TABLE IF NOT EXISTS pgl_proxy.students (
    registration_number TEXT PRIMARY KEY,
    id                UUID NOT NULL DEFAULT gen_random_uuid(),
    full_name         TEXT,
    login_id          TEXT,
    sis_id            TEXT,
    course            TEXT,
    role              TEXT,
    is_active         BOOLEAN NOT NULL DEFAULT TRUE,
    last_modified     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One-time migration for environments created before the matricula ->
-- registration_number rename; no-op once already renamed.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'pgl_proxy' AND table_name = 'students'
          AND column_name = 'matricula'
    ) THEN
        ALTER TABLE pgl_proxy.students RENAME COLUMN matricula TO registration_number;
    END IF;
END $$;

-- Keeps last_modified accurate automatically, instead of relying on every
-- caller to set it by hand on UPDATE.
CREATE OR REPLACE FUNCTION pgl_proxy.set_last_modified()
RETURNS TRIGGER AS $$
BEGIN
    NEW.last_modified = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_students_last_modified ON pgl_proxy.students;

CREATE TRIGGER trg_students_last_modified
BEFORE UPDATE ON pgl_proxy.students
FOR EACH ROW
EXECUTE FUNCTION pgl_proxy.set_last_modified();

-- One row per registration_number, tracking a fixed-window request
-- counter. Reset (window_start, request_count) whenever the current
-- window has expired. app/db.py locks the row (SELECT ... FOR UPDATE)
-- before reading/updating it so concurrent requests from the same
-- registration number can't race past the limit.
CREATE TABLE IF NOT EXISTS pgl_proxy.rate_limits (
    registration_number TEXT PRIMARY KEY REFERENCES pgl_proxy.students(registration_number),
    window_start   TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_count  INT NOT NULL DEFAULT 0
);

-- Quota of embeddings requests, kept apart from the chat quota.
CREATE TABLE IF NOT EXISTS pgl_proxy.embedding_rate_limits (
    registration_number TEXT PRIMARY KEY REFERENCES pgl_proxy.students(registration_number),
    window_start   TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_count  INT NOT NULL DEFAULT 0
);

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'pgl_proxy' AND table_name = 'rate_limits'
          AND column_name = 'matricula'
    ) THEN
        ALTER TABLE pgl_proxy.rate_limits RENAME COLUMN matricula TO registration_number;
    END IF;
END $$;
