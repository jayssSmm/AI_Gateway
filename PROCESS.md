# AI Gateway Progress

## Goal

Accept a prompt, select a suitable model, return its response, and track its cost. The repository already has pricing data; this document summarizes the implementation found so far and the next work needed to make the flow complete.

## What is implemented

- **Request and response types:** `app/semantics/message.py` defines the chat request/response data used by the router.
- **Model routes and metadata:** `app/routing/model_classification/classification.py` provides model and capability/tier route definitions. The router uses a caller-supplied capability and tier; prompt-to-capability inference is not part of the routing flow shown in the reviewed code.
- **Cost-aware routing:** `app/routing/cost_Based.py` filters route candidates by model metadata, capability, image support, price availability, registered adapter, and context window when configured. It estimates input and output tokens, ranks eligible models by estimated cost (or preserves route order when configured), and falls back to another candidate if an adapter fails.
- **Pricing and token estimates:** `app/routing/token_price/prices.py` supplies the input/output price maps used to estimate cost. Model-specific tokenizers and output-token estimation are also used by the router.
- **Usage and attempt tracking:** The API configures `PostgresUsageStore` in its lifespan. The router creates a request ID and records each model attempt, including estimated tokens/cost, elapsed time, success/failure, and provider-reported usage/cost on success. `db/init.sql` defines the `llm_attempts` table, while `InMemoryUsageStore` remains available for tests or standalone router use.
- **Adapters and tests:** Google and Groq adapter modules exist. `app/test/test_router.py` includes offline fake-adapter cases for routing, cost math, image accounting, fallback, and usage. It also offers live provider tests.
- **HTTP API and React form:** `app/main.py` exposes route options and a prompt endpoint that invokes the router and returns the answer, model, provider-reported tokens, and calculated cost. `frontend/` contains a React form for prompt, classification, and tier; tier choices are loaded from the backend's route table.

## Gaps and items to verify

- **Prompt classification:** The form asks the user to choose a classification; it does not infer a capability by analyzing prompt text.
- **Provider configuration:** The current default chat adapters use Groq. Set `GROQ_API_KEY` before submitting live prompts.
- **Database setup:** The API startup requires `DATABASE_URL` and a PostgreSQL database with the schema from `db/init.sql` already applied. `app/main.py` imports `asyncpg`, but `requirements.txt` does not currently declare it.
- **API test lifecycle:** In the focused run, 3 API tests passed and the successful-chat test failed because it uses `TestClient` without entering its lifespan context; the router is installed into app state during that lifespan.
- **Context limits and model data:** Context-window filtering is conditional on model metadata containing a context window. Confirm that configured models have the needed metadata and matching price/tokenizer entries.
- **Runtime verification:** Router tests use fake adapters; live model calls require provider credentials. The local API options endpoint and frontend build were verified previously, but the latest code changes need a fresh end-to-end check after fixing database setup and API test lifecycle.

## Suggested next steps

1. Add `asyncpg` to backend dependencies and document/apply the PostgreSQL schema as part of setup.
2. Update API tests to run within the application lifespan, then rerun the focused and full test suites.
3. Add a way to query or aggregate recorded attempts for cost reporting; persistence currently records attempts but no reporting endpoint was found.
4. Decide whether prompt-based classification should be added or whether the explicit selector is the intended behavior.
5. Complete and verify model metadata, pricing, and tokenizer coverage; run offline tests and then credentialed live provider checks.

## Running locally

Install backend dependencies with `python -m pip install -r requirements.txt`, set `DATABASE_URL` to a PostgreSQL connection string, and apply `db/init.sql` to that database before starting the API with `uvicorn app.main:app --reload`. Note that `asyncpg` is currently imported by the API but missing from `requirements.txt`. In another terminal, run `cd frontend && npm install && npm run dev`; open the Vite URL printed in the terminal. The Vite development server proxies `/api` requests to the API on port 8000.

## Assessment scope

The API and form are implemented, and the API now uses PostgreSQL to persist per-model attempt records. Database dependency/setup and API test lifespan handling still need attention. Live model requests require valid provider credentials, and classification remains a user-selected routing hint rather than prompt-derived inference.
