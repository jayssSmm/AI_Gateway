# Rough per-request output token estimates (visible answer + hidden reasoning)
OUTPUT_TOKEN_ESTIMATES = {
    "openai/gpt-oss-120b":    {"visible": 500, "reasoning": 1500},  # ~2000 total
    "openai/gpt-oss-20b":     {"visible": 400, "reasoning": 1000},  # ~1400
    "qwen/qwen3.8-27b":       {"visible": 600, "reasoning": 1400},  # ~2000 (if thinking mode is on)
    "gemini-3.8-flash":       {"visible": 600, "reasoning": 500},   # ~1100
    "gemini-3.6-flash":       {"visible": 600, "reasoning": 400},   # ~1000
    "gemini-3.5-flash-lite":  {"visible": 400, "reasoning": 0},     # ~400
    "gemini-3.1-flash-lite":  {"visible": 350, "reasoning": 0},     # ~350
}

def estimate_output_tokens(model, max_tokens=None):
    e = OUTPUT_TOKEN_ESTIMATES[model]
    est = e["visible"] + e["reasoning"]
    return min(est, max_tokens) if max_tokens else est