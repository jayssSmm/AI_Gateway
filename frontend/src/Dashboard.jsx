import { Fragment, useEffect, useMemo, useState } from "react";

const WINDOWS = [
  { value: "24h", label: "24 hours" },
  { value: "7d", label: "7 days" },
  { value: "30d", label: "30 days" },
];

const METRICS = [
  { key: "requests", label: "Model attempts", color: "#5167d8" },
  { key: "tokens", label: "Tokens used", color: "#11866f" },
  { key: "errors", label: "Failed attempts", color: "#d44b5b" },
];

async function readJson(response) {
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.detail || "The request could not be completed.");
  }
  return body;
}

function number(value) {
  return new Intl.NumberFormat("en-US").format(value || 0);
}

function currency(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 6,
    maximumFractionDigits: 8,
  }).format(value || 0);
}

function dateLabel(value, bucketSize, compact = false) {
  const date = new Date(value);
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    ...(bucketSize === "hour"
      ? compact
        ? { hour: "numeric" }
        : { hour: "numeric", minute: "2-digit" }
      : {}),
  }).format(date);
}

function MetricChart({ metric, points, bucketSize, selectedIndex, onSelect }) {
  const width = 760;
  const height = 235;
  const padding = { top: 16, right: 16, bottom: 40, left: 44 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const maxValue = Math.max(1, ...points.map((point) => point[metric.key]));
  const coordinates = points.map((point, index) => ({
    x:
      padding.left +
      (points.length <= 1 ? 0 : (index / (points.length - 1)) * plotWidth),
    y:
      padding.top +
      plotHeight -
      (point[metric.key] / maxValue) * plotHeight,
  }));
  const path = coordinates
    .map((point, index) => `${index === 0 ? "M" : "L"}${point.x},${point.y}`)
    .join(" ");
  const tickIndexes = [...new Set([0, Math.floor((points.length - 1) / 2), points.length - 1])];

  return (
    <section className="chart-card">
      <div className="chart-heading">
        <h3>{metric.label}</h3>
        <span>{bucketSize === "hour" ? "Hourly" : "Daily"}</span>
      </div>
      <div className="chart-scroll">
        <svg
          className="metric-chart"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${metric.label} over time`}
        >
          {[0, 0.5, 1].map((fraction) => {
            const y = padding.top + fraction * plotHeight;
            const value = Math.round(maxValue * (1 - fraction));
            return (
              <g key={fraction}>
                <line
                  x1={padding.left}
                  x2={width - padding.right}
                  y1={y}
                  y2={y}
                  className="chart-grid"
                />
                <text x={padding.left - 9} y={y + 4} textAnchor="end" className="chart-axis">
                  {number(value)}
                </text>
              </g>
            );
          })}
          {points.length > 1 && <path d={path} fill="none" stroke={metric.color} strokeWidth="2.5" />}
          {coordinates.map((point, index) => (
            <g key={points[index].timestamp}>
              <circle
                cx={point.x}
                cy={point.y}
                r={selectedIndex === index ? 6 : 4}
                fill={metric.color}
                stroke="white"
                strokeWidth="2"
                tabIndex="0"
                role="button"
                aria-label={`${dateLabel(points[index].timestamp, bucketSize)}: ${number(points[index][metric.key])} ${metric.label.toLowerCase()}`}
                onMouseEnter={() => onSelect(index)}
                onFocus={() => onSelect(index)}
                onClick={() => onSelect(index)}
              />
            </g>
          ))}
          {tickIndexes.map((index) => {
            const x = coordinates[index]?.x ?? padding.left;
            return (
              <text
                key={`${index}-${points[index]?.timestamp}`}
                x={x}
                y={height - 12}
                textAnchor={index === 0 ? "start" : index === points.length - 1 ? "end" : "middle"}
                className="chart-axis"
              >
                {points[index] ? dateLabel(points[index].timestamp, bucketSize, true) : ""}
              </text>
            );
          })}
        </svg>
      </div>
    </section>
  );
}

function BucketDetails({ point, bucketSize }) {
  if (!point) return null;
  const models = [...point.models].sort(
    (left, right) => right.requests - left.requests || left.model.localeCompare(right.model),
  );

  return (
    <section className="bucket-details" aria-live="polite">
      <div className="bucket-details-heading">
        <div>
          <div className="eyebrow">CHART DETAILS</div>
          <h3>{dateLabel(point.timestamp, bucketSize)}</h3>
        </div>
        <div className="bucket-totals">
          <span>{number(point.requests)} attempts</span>
          <span>{number(point.tokens)} tokens</span>
          <span>{number(point.errors)} errors</span>
          <span>{currency(point.costUsd)}</span>
        </div>
      </div>
      {models.length === 0 ? (
        <p className="empty-detail">No model attempts in this time bucket.</p>
      ) : (
        <div className="model-table-wrap">
          <table className="model-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Attempts</th>
                <th>Errors</th>
                <th>Avg latency</th>
                <th>Actual tokens</th>
                <th>Est. failed tokens</th>
                <th>Actual cost</th>
              </tr>
            </thead>
            <tbody>
              {models.map((item) => (
                <Fragment key={item.model}>
                  <tr>
                    <td>{item.model}</td>
                    <td>{number(item.requests)}</td>
                    <td>{number(item.errors)}</td>
                    <td>{Math.round(item.avgLatencyMs)} ms</td>
                    <td>
                      {number(item.inputTokens)} in / {number(item.outputTokens)} out
                    </td>
                    <td>{number(item.estimatedFailedTokens)}</td>
                    <td>{currency(item.costUsd)}</td>
                  </tr>
                  {item.errorTypes.length > 0 && (
                    <tr className="model-errors">
                      <td colSpan="7">
                        Error types: {item.errorTypes.join(", ")}
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export default function Dashboard() {
  const [filters, setFilters] = useState({ models: [], tiers: [] });
  const [filtersLoaded, setFiltersLoaded] = useState(false);
  const [window, setWindow] = useState("24h");
  const [tier, setTier] = useState("");
  const [model, setModel] = useState("");
  const [summary, setSummary] = useState(null);
  const [selectedIndex, setSelectedIndex] = useState(-1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    fetch("/api/dashboard/filters")
      .then(readJson)
      .then((data) => {
        if (active) setFilters(data);
      })
      .catch((loadError) => {
        if (active) setError(loadError.message);
      })
      .finally(() => {
        if (active) setFiltersLoaded(true);
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!filtersLoaded) return undefined;
    const controller = new AbortController();
    const params = new URLSearchParams({ window });
    if (tier) params.set("tier", tier);
    if (model) params.set("model", model);

    setLoading(true);
    setError("");
    fetch(`/api/dashboard/summary?${params}`, { signal: controller.signal })
      .then(readJson)
      .then((data) => {
        setSummary(data);
        setSelectedIndex(data.points.length - 1);
      })
      .catch((loadError) => {
        if (loadError.name !== "AbortError") setError(loadError.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [filtersLoaded, window, tier, model]);

  const selectedPoint = useMemo(
    () => summary?.points[selectedIndex] ?? null,
    [summary, selectedIndex],
  );
  const totals = summary?.totals ?? {
    requests: 0,
    tokens: 0,
    errors: 0,
    costUsd: 0,
  };

  return (
    <main className="dashboard-shell">
      <header className="dashboard-header">
        <div>
          <div className="eyebrow">AI GATEWAY / ANALYTICS</div>
          <h1>Model dashboard</h1>
          <p>Inspect model attempts, token usage, failures, and spend.</p>
        </div>
        <div className="dashboard-filters" aria-label="Dashboard filters">
          <label>
            <span>Tier</span>
            <select value={tier} onChange={(event) => setTier(event.target.value)}>
              <option value="">All tiers</option>
              {filters.tiers.map((item) => (
                <option key={item} value={item}>{item}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Model</span>
            <select value={model} onChange={(event) => setModel(event.target.value)}>
              <option value="">All models</option>
              {filters.models.map((item) => (
                <option key={item} value={item}>{item}</option>
              ))}
            </select>
          </label>
        </div>
      </header>

      <div className="window-switcher" role="group" aria-label="Time window">
        {WINDOWS.map((option) => (
          <button
            type="button"
            key={option.value}
            className={window === option.value ? "selected" : ""}
            aria-pressed={window === option.value}
            onClick={() => setWindow(option.value)}
          >
            {option.label}
          </button>
        ))}
      </div>

      {error && <p className="error-message" role="alert">{error}</p>}

      <section className={`kpi-grid ${loading ? "is-loading" : ""}`} aria-label="Summary totals">
        <article className="kpi-card">
          <span>Model attempts</span>
          <strong>{number(totals.requests)}</strong>
          <small>Each model fallback attempt is counted</small>
        </article>
        <article className="kpi-card">
          <span>Tokens used</span>
          <strong>{number(totals.tokens)}</strong>
          <small>Provider-reported tokens from successful attempts</small>
        </article>
        <article className="kpi-card">
          <span>Cost so far</span>
          <strong>{currency(totals.costUsd)}</strong>
          <small>Provider-reported usage priced at the configured rates</small>
        </article>
        <article className="kpi-card">
          <span>Failed attempts</span>
          <strong>{number(totals.errors)}</strong>
          <small>Includes failures before a successful fallback</small>
        </article>
      </section>

      {loading && <p className="dashboard-status">Loading dashboard data…</p>}
      {!loading && summary && (
        <>
          <section className="charts-grid" aria-label="Model activity charts">
            {METRICS.map((metric) => (
              <MetricChart
                key={metric.key}
                metric={metric}
                points={summary.points}
                bucketSize={summary.bucketSize}
                selectedIndex={selectedIndex}
                onSelect={setSelectedIndex}
              />
            ))}
          </section>
          <BucketDetails point={selectedPoint} bucketSize={summary.bucketSize} />
        </>
      )}
      {!loading && summary?.totals.requests === 0 && (
        <p className="dashboard-status">No model attempts found for these filters.</p>
      )}
    </main>
  );
}
