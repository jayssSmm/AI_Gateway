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

## Gaps and items to verify

- **End-to-end API flow:** The reviewed sources did not establish a FastAPI HTTP endpoint that accepts a request and invokes `CostRouter.execute()`. Verify whether this wiring exists elsewhere; if not, add it.
- **How a prompt determines its route:** `CostRouter.execute()` requires `capability` and `tier` as inputs. A step that infers those values from the prompt was not identified in the reviewed flow. Decide whether callers provide them or a separate classification step should.
- **Chat adapter wiring:** `build_default_adapters()` registers Gemini classes named `Gemini...Classifier`, while the router expects adapters with a `generate()` method. The router comments distinguish moderation classifiers from chat adapters, and the live test harness checks the `generate()` contract. Verify these registrations and use chat adapters for chat routes.
- **Durable cost records:** Replace or supplement the process-local usage store with a database-backed implementation before relying on usage totals across restarts or instances.
- **Context limits and model data:** Context-window filtering is conditional on model metadata containing a context window. Confirm that configured models have the needed metadata and matching price/tokenizer entries.
- **Runtime verification:** The offline tests use fake adapters; live tests depend on provider credentials. This assessment did not run either test mode, so current runtime results are unknown.

## Suggested next steps

1. Verify the app entry point and connect an HTTP chat endpoint to request validation, route selection, `CostRouter.execute()`, and response serialization.
2. Define whether capability/tier are caller-provided or inferred from the prompt, then implement the missing inference step if required.
3. Ensure each configured model has a chat adapter that satisfies the router's `generate()` contract; add focused tests for the default registry.
4. Implement persistent usage storage and decide how recorded usage will be queried or aggregated for cost reporting.
5. Complete and verify model metadata, pricing, and tokenizer coverage; run offline tests and then credentialed live provider checks.

## Assessment scope

This is a source-based progress summary, not confirmation that the service currently runs end to end. In particular, HTTP endpoint wiring, prompt classification, and live provider behavior still need verification.
