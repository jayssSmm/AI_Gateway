GUARDRAILS = {
    "content_policy": "openai/gpt-oss-safeguard-20b",
    "prompt_injection": "meta-llama/llama-prompt-guard-2-86m",
}

# Model metadata: add provider, context_window, cost_in, cost_out, etc. here
MODELS = {
    "openai/gpt-oss-120b":          {"tier": "premium",  "caps": {"text", "reasoning"}},
    "qwen/qwen3.8-27b":             {"tier": "standard", "caps": {"text", "reasoning", "vision"}},
    "openai/gpt-oss-20b":           {"tier": "economy",  "caps": {"text", "reasoning"}},
}

# (capability, tier) -> models, ordered by preference (first = primary, rest = fallbacks)
ROUTES = {
    ("reasoning", "premium"):  ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
    ("reasoning", "standard"): ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
    ("reasoning", "economy"):  ["openai/gpt-oss-20b"],

    ("vision", "premium"):     ["qwen/qwen3.8-27b"],
    ("vision", "standard"):    ["qwen/qwen3.8-27b"],

    ("text", "premium"):       ["openai/gpt-oss-120b"],
    ("text", "economy"):       ["openai/gpt-oss-20b"],
    ("text", "budget"):        ["openai/gpt-oss-20b"],
}