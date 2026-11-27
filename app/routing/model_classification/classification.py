GUARDRAILS = {
    "content_policy": "openai/gpt-oss-safeguard-20b",
    "prompt_injection": "meta-llama/llama-prompt-guard-2-86m",
}

# Model metadata: add provider, context_window, cost_in, cost_out, etc. here
MODELS = {
    "openai/gpt-oss-120b":          {"tier": "premium",  "caps": {"text", "reasoning"}},
    "qwen/qwen3.8-27b":             {"tier": "standard", "caps": {"text", "reasoning", "vision"}},
    "openai/gpt-oss-20b":           {"tier": "economy",  "caps": {"text", "reasoning"}},
    "gemini-3.8-flash":             {"tier": "premium",  "caps": {"text", "vision"}},
    "gemini-3.6-flash":             {"tier": "standard", "caps": {"text", "vision"}},
    "gemini-3.5-flash-lite":        {"tier": "economy",  "caps": {"text"}},
    "gemini-3.1-flash-lite":        {"tier": "budget",   "caps": {"text"}},
}

# (capability, tier) -> models, ordered by preference (first = primary, rest = fallbacks)
ROUTES = {
    ("reasoning", "premium"):  ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
    ("reasoning", "standard"): ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
    ("reasoning", "economy"):  ["openai/gpt-oss-20b"],

    ("vision", "premium"):     ["gemini-3.8-flash", "qwen/qwen3.8-27b"],
    ("vision", "standard"):    ["gemini-3.6-flash", "qwen/qwen3.8-27b"],

    ("text", "economy"):       ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "openai/gpt-oss-20b"],
    ("text", "budget"):        ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "openai/gpt-oss-20b"],
}