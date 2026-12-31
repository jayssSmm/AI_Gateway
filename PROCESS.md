# AI Gateway Progress

## Goal

Accept a prompt, select a suitable model, return its response, and track its cost. The repository already has pricing data; this document summarizes the implementation found so far and the next work needed to make the flow complete.

## What is implemented

- **Request and response types:** `app/semantics/message.py` defines the chat request/response data used by the router.
- **Model routes and metadata:** `app/routing/model_classification/classification.py` provides model and capability/tier route definitions. The API classifies the prompt first, then combines that result with the tier selected by the user.
- **Prompt classification:** `app/routing/model_classification/embeddings.py` compares prompt embeddings against text and reasoning examples; prompts containing images are classified as vision. It returns a capability and similarity margin. If embedding fails, it logs the error and falls back to reasoning.
- **Cost-aware routing:** `app/routing/cost_Based.py` filters route candidates by model metadata, capability, image support, price availability, registered adapter, and context window when configured. It estimates input and output tokens, ranks eligible models by estimated cost (or preserves route order when configured), and falls back to another candidate if an adapter fails.
- **Pricing and token estimates:** `app/routing/token_price/prices.py` supplies the input/output price maps used to estimate cost. Model-specific tokenizers and output-token estimation are also used by the router.
- **Usage and attempt tracking:** The API configures `PostgresUsageStore` in its lifespan. The router creates a request ID and records each model attempt, including estimated tokens/cost, elapsed time, success/failure, and provider-reported usage/cost on success. `db/init.sql` defines the `llm_attempts` table, while `InMemoryUsageStore` remains available for tests or standalone router use.
- **Adapters and tests:** Google and Groq adapter modules exist. `app/test/test_router.py` includes offline fake-adapter cases for routing, cost math, image accounting, fallback, and usage. It also offers live provider tests.
- **HTTP API and React form:** `app/main.py` exposes route options and a prompt endpoint that classifies each prompt before invoking the router. `frontend/` lets users enter a prompt and select a tier; it displays the answer, auto-detected classification, model, provider-reported tokens, and calculated cost.

## Gaps and items to verify

- **Classifier tuning and coverage:** The embedding classifier currently distinguishes text from reasoning using hand-written example prompts and an untested starting margin. It can select vision for image requests, but the current frontend/API submission only sends text prompts. Evaluate the classifier on representative prompts and tune its threshold; consider adding more capabilities/examples as needed.
- **Tier compatibility:** The selected tier must have a route for the classifier's chosen capability. For example, text currently has economy/budget routes, while reasoning has premium/standard/economy; an incompatible selection is rejected with HTTP 422.
- **Provider configuration:** The current default chat adapters use Groq. Set `GROQ_API_KEY` before submitting live prompts.
- **Database setup:** The API startup requires `DATABASE_URL` and a PostgreSQL database with the schema from `db/init.sql` already applied. `asyncpg` is included in `requirements.txt`.
- **Context limits and model data:** Context-window filtering is conditional on model metadata containing a context window. Confirm that configured models have the needed metadata and matching price/tokenizer entries.
- **Runtime verification:** Router tests use fake adapters; live model calls require provider credentials. The local API options endpoint and frontend build were verified previously, but the latest code changes need a fresh end-to-end check after fixing database setup and API test lifecycle.

## Suggested next steps

1. Add a way to query or aggregate recorded attempts for cost reporting; persistence currently records attempts but no reporting endpoint was found.
2. Complete and verify model metadata, pricing, and tokenizer coverage; run offline tests and then credentialed live provider checks.

## Running locally

Install backend dependencies with `python -m pip install -r requirements.txt`, set `DATABASE_URL` to a PostgreSQL connection string, and apply `db/init.sql` to that database before starting the API with `uvicorn app.main:app --reload`. The first real prompt classification may download the FastEmbed model. In another terminal, run `cd frontend && npm install && npm run dev`; open the Vite URL printed in the terminal. The Vite development server proxies `/api` requests to the API on port 8000.

## Assessment scope

The API and form are implemented, and the API uses PostgreSQL to persist per-model attempt records. Prompt capability is selected server-side by the embeddings classifier; users choose only the tier. The API tests now enter the application lifespan. Live model requests require valid provider credentials.
