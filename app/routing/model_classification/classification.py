GUARDRAILS = {
    "content_policy": "openai/gpt-oss-safeguard-20b",
    "prompt_injection": "meta-llama/llama-prompt-guard-2-86m",
}

# Model metadata: add provider, context_window, cost_in, cost_out, etc. here
MODELS = {
    "openai/gpt-oss-120b":          {"tier": "premium",  "caps": {"text", "reasoning"}},
    "qwen/qwen3.8-27b":             {"tier": "premium", "caps": {"text", "reasoning", "vision"}},
    "openai/gpt-oss-20b":           {"tier": "economy",  "caps": {"text", "reasoning"}},
}

# (capability, tier) -> models, ordered by preference (first = primary, rest = fallbacks)
GPT_120B = "openai/gpt-oss-120b"
GPT_20B = "openai/gpt-oss-20b"
QWEN = "qwen/qwen3.8-27b"

ROUTES = {
    # reasoning
    ("reasoning", "premium"):  [GPT_120B, QWEN],
    ("reasoning", "standard"): [GPT_120B, GPT_20B],
    ("reasoning", "economy"):  [GPT_20B, GPT_120B],

    # text
    ("text", "premium"):       [GPT_120B, QWEN],
    ("text", "standard"):      [GPT_120B, GPT_20B],
    ("text", "economy"):       [GPT_20B, GPT_120B],

    # vision: qwen is the only image model in your lineup
    ("vision", "premium"):     [QWEN],
    ("vision", "standard"):    [QWEN],
    ("vision", "economy"):     [QWEN],
}