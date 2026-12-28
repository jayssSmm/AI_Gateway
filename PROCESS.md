# AI Gateway Progress

## Goal

Accept a prompt, select a suitable model, return its response, and track its cost. The repository already has pricing data; this document summarizes the implementation found so far and the next work needed to make the flow complete.

## What is implemented

- **Request and response types:** `app/semantics/message.py` defines the chat request/response data used by the router.
- **Model routes and metadata:** `app/routing/model_classification/classification.py` provides model and capability/tier route definitions. The router uses a caller-supplied capability and tier; prompt-to-capability inference is not part of the routing flow shown in the reviewed code.
- **Cost-aware routing:** `app/routing/cost_Based.py` filters route candidates by model metadata, capability, image support, price availability, registered adapter, and context window when configured. It estimates input and output tokens, ranks eligible models by estimated cost (or preserves route order when configured), and falls back to another candidate if an adapter fails.
- **Pricing and token estimates:** `app/routing/token_price/prices.py` supplies the input/output price maps used to estimate cost. Model-specific tokenizers and output-token estimation are also used by the router.
- **Usage accounting:** On success, the router records provider-reported token counts and calculates cost from those counts. The default `InMemoryUsageStore` is process-local, so its data is lost when the process restarts; the `UsageStore` protocol is an extension point for persistent storage.
- **Adapters and tests:** Google and Groq adapter modules exist. `app/test/test_router.py` includes offline fake-adapter cases for routing, cost math, image accounting, fallback, and usage. It also offers live provider tests.
- **HTTP API and React form:** `app/main.py` exposes route options and a prompt endpoint that invokes the router and returns the answer, model, provider-reported tokens, and calculated cost. `frontend/` contains a React form for prompt, classification, and tier; tier choices are loaded from the backend's route table.

## Gaps and items to verify

- **Prompt classification:** The form asks the user to choose a classification; it does not infer a capability by analyzing prompt text.
- **Provider configuration:** The current default chat adapters use Groq. Set `GROQ_API_KEY` before submitting live prompts.
- **Durable cost records:** Replace or supplement the process-local usage store with a database-backed implementation before relying on usage totals across restarts or instances.
- **Context limits and model data:** Context-window filtering is conditional on model metadata containing a context window. Confirm that configured models have the needed metadata and matching price/tokenizer entries.
- **Runtime verification:** Offline tests use fake adapters; live tests require provider credentials. Run them locally before treating live provider behavior as verified.

## Suggested next steps

1. Implement a persistent `UsageStore` and decide how recorded usage will be queried or aggregated for cost reporting.
2. Decide whether prompt-based classification should be added or whether the explicit selector is the intended behavior.
3. Complete and verify model metadata, pricing, and tokenizer coverage; run offline tests and then credentialed live provider checks.

## Running locally

Install backend dependencies with `python -m pip install -r requirements.txt`, then start the API with `uvicorn app.main:app --reload`. In another terminal, run `cd frontend && npm install && npm run dev`; open the Vite URL printed in the terminal. The Vite development server proxies `/api` requests to the API on port 8000.

## Assessment scope

The API and form are implemented, but live model requests require valid provider credentials. Usage storage is still process-local, and classification remains a user-selected routing hint rather than prompt-derived inference.
