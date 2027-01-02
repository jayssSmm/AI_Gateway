# AI Gateway Progress

## Goal

Accept a prompt, select a suitable model, return its response, and track its cost. The repository already has pricing data; this document summarizes the implementation found so far and the next work needed to make the flow complete.

## What is implemented

- **Request and response types:** `app/semantics/message.py` defines the chat request/response data used by the router.
- **Model routes and metadata:** `app/routing/model_classification/classification.py` provides model and capability/tier route definitions. The API classifies the prompt first, then combines that result with the tier selected by the user.
- **Prompt classification:** `app/routing/model_classification/embeddings.py` compares prompt embeddings against text and reasoning examples; prompts containing images are classified as vision. It returns a capability and similarity margin. If embedding fails, it logs the error and falls back to reasoning.
- **Cost-aware routing:** `app/routing/cost_Based.py` filters route candidates by model metadata, capability, image support, price availability, registered adapter, and context window when configured. It estimates input and output tokens, preserves configured primary/fallback order by default, and falls back to another candidate if an adapter fails.
- **Pricing and token estimates:** `app/routing/token_price/prices.py` supplies the input/output price maps used to estimate cost. Model-specific tokenizers and output-token estimation are also used by the router.
- **Usage and attempt tracking:** The API configures `SQLiteUsageStore` in its lifespan. The router creates a request ID and records each model attempt, including estimated tokens/cost, elapsed time, success/failure, and provider-reported usage/cost on success. `db/init.sql` defines the SQLite `llm_attempts` table, while `InMemoryUsageStore` remains available for tests or standalone router use.
- **Adapters and tests:** Chat and safeguard adapters use the OpenAI Python SDK against Groq's OpenAI-compatible API; Google adapters remain available. `app/test/test_router.py` includes offline fake-adapter cases for routing, cost math, image accounting, fallback, and usage. It also offers live provider tests.
- **HTTP API and React form:** `app/main.py` exposes route options and a prompt endpoint that classifies each prompt before invoking the router. `frontend/` lets users enter a prompt and select a tier; it displays the answer, auto-detected classification, model, provider-reported tokens, and calculated cost.
- **Streaming chat:** `POST /api/chat` streams server-sent events: text deltas followed by a final event containing model, usage, classification, and cost. It uses provider usage when present; if usage metadata is unavailable, the stream falls back to tokenizer-based token estimates, marks them estimated, and stores them only in estimated database fields. The React chat view appends chunks as they arrive and shows final cost/usage when complete.
- **Dashboard API:** `app/main.py` composes APIRouters from `app/fastapi/`. `GET /api/dashboard/filters` returns distinct models/tiers, and `GET /api/dashboard/summary` returns filtered KPI totals and hourly/daily buckets from `llm_attempts`.
- **Dashboard UI:** The React dashboard supports 24-hour, 7-day, and 30-day windows plus all/specific tier and model filters. Interactive SVG charts show attempts, actual tokens, and failed attempts; hovering a bucket shows per-model attempts, error types, latency, actual tokens, estimated failed tokens, and cost.
- **Dashboard counting semantics:** Each `llm_attempts` row counts as one model attempt/request; each failed attempt counts as an error, including failures followed by successful fallback. Actual token/cost totals include successful attempts only. Failed-attempt token estimates are separately labeled in the hover detail.

## Gaps and items to verify

- **Classifier tuning and coverage:** The embedding classifier currently distinguishes text from reasoning using hand-written example prompts and an untested starting margin. It can select vision for image requests, but the current frontend/API submission only sends text prompts. Evaluate the classifier on representative prompts and tune its threshold; consider adding more capabilities/examples as needed.
- **Tier compatibility:** The selected tier must have a route for the classifier's chosen capability. For example, text currently has economy/budget routes, while reasoning has premium/standard/economy; an incompatible selection is rejected with HTTP 422.
- **Provider configuration:** The OpenAI Python SDK is configured to call Groq's OpenAI-compatible endpoint for the default chat models. Set `GROQ_API_KEY` before submitting live prompts.
- **Streaming fallback:** The router retries another eligible model if a stream fails before returning text. Once text has been sent to the client, it reports failure rather than switching models and mixing two answers.
- **Database setup:** The API creates a SQLite database at `SQLITE_DATABASE_PATH` (default `data/gateway.sqlite3`) and initializes its schema from `db/init.sql`. No database server is required. Existing PostgreSQL DDL is retained as `db/init.postgres.sql` for the legacy source database; this code change does not transfer existing rows.
- **Dashboard query performance:** The schema indexes `created_at` and `(model, created_at)`; consider a tier/time index if filtered dashboard queries become slow at production data volume.
- **Context limits and model data:** Context-window filtering is conditional on model metadata containing a context window. Confirm that configured models have the needed metadata and matching price/tokenizer entries.
- **Runtime verification:** Router and dashboard tests use fakes; live model calls require provider credentials. Shell test/build commands could not be run in the current sandbox because it cannot start without `slirp4netns`.

## Suggested next steps

1. Run the new dashboard API tests and frontend production build in an environment where shell commands can start.
2. Verify dashboard SQL against PostgreSQL with `db/init.sql` applied and inspect query performance as attempt history grows.
3. Complete and verify model metadata, pricing, and tokenizer coverage; run credentialed live provider checks.

## Running locally

Install backend dependencies with `python -m pip install -r requirements.txt`, optionally set `SQLITE_DATABASE_PATH` (for example `data/gateway.sqlite3`), then start the API with `uvicorn app.main:app --reload`. The database and tables are created automatically. The first real prompt classification may download the FastEmbed model. In another terminal, run `cd frontend && npm install && npm run dev`; open the Vite URL printed in the terminal. The Vite development server proxies `/api` requests to the API on port 8000.

Existing PostgreSQL rows are not copied automatically. When transferring them, preserve the attempt IDs, store UUIDs as text, normalize `created_at` to UTC ISO 8601 text, store `success` as `0`/`1`, and keep cost values as decimal strings.

## Assessment scope

The API and form are implemented, chat responses stream to the browser with a final usage/cost event, and the API uses SQLite to persist per-model attempt records. The dashboard routes and interactive SVG UI are implemented with attempt-level request/error counts and successful-attempt actual usage totals. Prompt capability is selected server-side by the embeddings classifier; users choose only the tier. Existing PostgreSQL data must be transferred separately into the SQLite schema; this setup does not migrate data. Streaming and dashboard database integration need runtime verification.
