CREATE TABLE llm_attempts (
    id                BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id        UUID        NOT NULL,  -- groups fallbacks of one request
    attempt_no        SMALLINT    NOT NULL CHECK (attempt_no >= 1),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    model             TEXT        NOT NULL,
    capability        TEXT        NOT NULL,
    tier              TEXT        NOT NULL,
    success           BOOLEAN     NOT NULL,
    error_type        TEXT,
    latency_ms        INTEGER     NOT NULL CHECK (latency_ms >= 0),
    est_input_tokens  INTEGER     NOT NULL,
    est_output_tokens INTEGER     NOT NULL,
    est_cost_usd      NUMERIC(14,10) NOT NULL,
    input_tokens      INTEGER,               -- NULL if the call failed
    output_tokens     INTEGER,
    cost_usd          NUMERIC(14,10),
    UNIQUE (request_id, attempt_no),
    CHECK (success = (error_type IS NULL))
);

CREATE INDEX ON llm_attempts (created_at);
CREATE INDEX ON llm_attempts (model, created_at);