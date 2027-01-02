CREATE TABLE IF NOT EXISTS llm_attempts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id        TEXT    NOT NULL,
    attempt_no        INTEGER NOT NULL CHECK (attempt_no >= 1),
    created_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')),
    model             TEXT    NOT NULL,
    capability        TEXT    NOT NULL,
    tier              TEXT    NOT NULL,
    success           INTEGER NOT NULL CHECK (success IN (0, 1)),
    error_type        TEXT,
    latency_ms        INTEGER NOT NULL CHECK (latency_ms >= 0),
    est_input_tokens  INTEGER NOT NULL,
    est_output_tokens INTEGER NOT NULL,
    est_cost_usd      TEXT    NOT NULL,
    input_tokens      INTEGER,
    output_tokens     INTEGER,
    cost_usd          TEXT,
    UNIQUE (request_id, attempt_no),
    CHECK (success = (error_type IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_llm_attempts_created_at
    ON llm_attempts (created_at);
CREATE INDEX IF NOT EXISTS idx_llm_attempts_model_created_at
    ON llm_attempts (model, created_at);