import { useEffect, useMemo, useState } from "react";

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
  const [classifications, setClassifications] = useState([]);
  const [classification, setClassification] = useState("");
  const [tier, setTier] = useState("");
  const [prompt, setPrompt] = useState("");
  const [result, setResult] = useState(null);
  const [loadingOptions, setLoadingOptions] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const selectedClassification = useMemo(
    () => classifications.find((item) => item.value === classification),
    [classifications, classification],
  );

  useEffect(() => {
    let active = true;

    fetch("/api/options")
      .then(readJson)
      .then((data) => {
        if (!active) return;
        const options = data.classifications || [];
        setClassifications(options);
        if (options.length > 0) {
          setClassification(options[0].value);
          setTier(options[0].tiers[0] || "");
        }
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

  function changeClassification(event) {
    const nextClassification = event.target.value;
    const nextOption = classifications.find(
      (item) => item.value === nextClassification,
    );
    setClassification(nextClassification);
    setTier(nextOption?.tiers[0] || "");
    setResult(null);
    setError("");
  }

  async function submitPrompt(event) {
    event.preventDefault();
    setSubmitting(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, classification, tier }),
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
    Boolean(classification) &&
    Boolean(tier);

  return (
    <main className="page-shell">
      <section className="gateway-card" aria-labelledby="page-title">
        <div className="eyebrow">AI GATEWAY</div>
        <h1 id="page-title">Ask a model</h1>
        <p className="intro">
          Choose a classification and tier. The gateway picks an available
          model and reports the cost from its actual token usage.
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

          <div className="select-row">
            <div className="field">
              <label htmlFor="classification">Classification</label>
              <select
                id="classification"
                value={classification}
                onChange={changeClassification}
                disabled={loadingOptions || classifications.length === 0}
              >
                {classifications.map((item) => (
                  <option value={item.value} key={item.value}>
                    {item.value.charAt(0).toUpperCase() + item.value.slice(1)}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="tier">Tier</label>
              <select
                id="tier"
                value={tier}
                onChange={(event) => setTier(event.target.value)}
                disabled={!selectedClassification}
              >
                {(selectedClassification?.tiers || []).map((option) => (
                  <option value={option} key={option}>
                    {option.charAt(0).toUpperCase() + option.slice(1)}
                  </option>
                ))}
              </select>
            </div>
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
              {result.model} · {result.inputTokens} input /{" "}
              {result.outputTokens} output tokens
            </p>
            <div className="answer">{result.answer}</div>
          </section>
        )}
      </section>
      <footer>Model cost is calculated from provider-reported token usage.</footer>
    </main>
  );
}
