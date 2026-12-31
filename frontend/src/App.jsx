import { useEffect, useState } from "react";
import Dashboard from "./Dashboard.jsx";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

async function readJson(response) {
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.detail || "The request could not be completed.");
  }
  return body;
}

function formatCost(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 6,
    maximumFractionDigits: 8,
  }).format(value);
}

export default function App() {
  const [activeView, setActiveView] = useState("chat");
  const [tiers, setTiers] = useState([]);
  const [tier, setTier] = useState("");
  const [prompt, setPrompt] = useState("");
  const [result, setResult] = useState(null);
  const [loadingOptions, setLoadingOptions] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    fetch("/api/options")
      .then(readJson)
      .then((data) => {
        if (!active) return;
        const options = data.tiers || [];
        setTiers(options);
        setTier(options[0] || "");
      })
      .catch((loadError) => {
        if (active) setError(loadError.message);
      })
      .finally(() => {
        if (active) setLoadingOptions(false);
      });

    return () => {
      active = false;
    };
  }, []);

  async function submitPrompt(event) {
    event.preventDefault();
    setSubmitting(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, tier }),
      });
      setResult(await readJson(response));
    } catch (submitError) {
      setError(submitError.message);
    } finally {
      setSubmitting(false);
    }
  }

  const canSubmit =
    !loadingOptions &&
    !submitting &&
    prompt.trim().length > 0 &&
    tiers.length > 0 &&
    Boolean(tier);

  return (
    <div className="app-shell">
      <nav className="app-nav" aria-label="Main navigation">
        <span className="app-brand">AI Gateway</span>
        <div>
          <button
            type="button"
            className={activeView === "chat" ? "active" : ""}
            aria-current={activeView === "chat" ? "page" : undefined}
            onClick={() => setActiveView("chat")}
          >
            Chat
          </button>
          <button
            type="button"
            className={activeView === "dashboard" ? "active" : ""}
            aria-current={activeView === "dashboard" ? "page" : undefined}
            onClick={() => setActiveView("dashboard")}
          >
            Dashboard
          </button>
        </div>
      </nav>
      {activeView === "dashboard" ? (
        <Dashboard />
      ) : (
      <main className="page-shell">
      <section className="gateway-card" aria-labelledby="page-title">
        <div className="eyebrow">AI GATEWAY</div>
        <h1 id="page-title">Ask a model</h1>
        <p className="intro">
          The gateway classifies your prompt, selects an available model, and
          reports the cost from its actual token usage.
        </p>

        <form onSubmit={submitPrompt}>
          <label htmlFor="prompt">Your prompt</label>
          <textarea
            id="prompt"
            name="prompt"
            rows="6"
            placeholder="What would you like the model to do?"
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            required
          />

          <div className="field tier-field">
            <label htmlFor="tier">Tier</label>
            <select
              id="tier"
              value={tier}
              onChange={(event) => {
                setTier(event.target.value);
                setResult(null);
                setError("");
              }}
              disabled={loadingOptions || tiers.length === 0}
            >
              {tiers.map((option) => (
                <option value={option} key={option}>
                  {option.charAt(0).toUpperCase() + option.slice(1)}
                </option>
              ))}
            </select>
          </div>

          {error && (
            <p className="error-message" role="alert">
              {error}
            </p>
          )}

          <button type="submit" disabled={!canSubmit}>
            {submitting ? "Waiting for model..." : "Get response"}
          </button>
        </form>

        {result && (
          <section className="result" aria-live="polite">
            <div className="result-heading">
              <h2>Response</h2>
              <span className="cost">{formatCost(result.costUsd)}</span>
            </div>
            <p className="model-line">
              Classified as {result.classification} · {result.model} ·{" "}
              {result.inputTokens} input /{" "}
              {result.outputTokens} output tokens
            </p>
            <div className="answer">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {result.answer ?? ""}
              </ReactMarkdown>
            </div>
          </section>
        )}
      </section>
      <footer>Model cost is calculated from provider-reported token usage.</footer>
      </main>
      )}
    </div>
  );
}
