MODEL_OUTPUT_RATIOS = {
    "openai/gpt-oss-120b": {
        "reasoning": 1.20,
    },

    "openai/gpt-oss-20b": {
        "reasoning": 0.80,
    },

    "qwen/qwen3.8-27b": {
        "reasoning": 1.00,
        "vision": 0.60,
    },

    "openai/gpt-oss-safeguard-20b": {
        "safety": 0.05,
    },

    "meta-llama/llama-prompt-guard-2-86m": {
        "security": 0.02,
    },

    "gemini-3.8-flash": {
        "vision": 0.70,
    },

    "gemini-3.6-flash": {
        "reasoning": 0.60,
        "vision": 0.50,
    },

    "gemini-3.5-flash-lite": {
        "text": 0.30,
    },

    "gemini-3.1-flash-lite": {
        "text": 0.20,
    },
}
DEFAULT_RATIO = 0.5

# (floor, ceiling) on estimated output tokens per model
OUTPUT_BOUNDS = {
    # model: (floor, ceiling)
    "openai/gpt-oss-120b":                 (1024, 8192),
    "openai/gpt-oss-20b":                  (1024, 6144),
    "qwen/qwen3.8-27b":                    (128, 6144),

    # Gemini: limits not checked
    "gemini-3.8-flash":                    (128, 8192),
    "gemini-3.6-flash":                    (128, 6144),
    "gemini-3.5-flash-lite":               (32, 2048),
    "gemini-3.1-flash-lite":               (32, 2048),

    "openai/gpt-oss-safeguard-20b":        (256, 1024),
    "meta-llama/llama-prompt-guard-2-86m": (1, 5),
}

def estimate_output_tokens(model: str, capability: str, input_tokens: int,
                           max_tokens: int | None = None) -> int:
    ratios = MODEL_OUTPUT_RATIOS[model]
    ratio = ratios.get(capability)
    if ratio is None:
        # capability not listed for this model: use the model's average ratio
        ratio = sum(ratios.values()) / len(ratios) if ratios else DEFAULT_RATIO

    lo, hi = OUTPUT_BOUNDS[model]
    est = max(lo, min(hi, int(input_tokens * ratio)))
    return min(est, max_tokens) if max_tokens else est

if __name__ == "__main__":
    output = estimate_output_tokens(
        "openai/gpt-oss-120b", "reasoning", 500
    )
    print("openai/gpt-oss-120b =", output)