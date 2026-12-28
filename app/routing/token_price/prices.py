"""
* Prices per million tokens

* Promotional Gemini pricing through December 31, 2026,
  where applicable. Standard prices may differ by provider, 
  region, billing tier, modality, or pricing period.
"""

input_prices = {
    "openai/gpt-oss-120b": 0.15,
    "openai/gpt-oss-20b": 0.075,
    "qwen/qwen3.8-27b": 0.80,
    "openai/gpt-oss-safeguard-20b": 0.075,
    "meta-llama/Llama-Prompt-Guard-2-86M": 0.04,
    "gemini-3.8-flash": 0.375,
    "gemini-3.6-flash": 0.375,
    "gemini-3.5-flash-lite": 0.15,
    "gemini-3.1-flash-lite": 0.125,
}

output_prices = {
    "openai/gpt-oss-120b": 0.60,
    "openai/gpt-oss-20b": 0.30,
    "qwen/qwen3.8-27b": 4.00,
    "openai/gpt-oss-safeguard-20b": 0.30,
    "meta-llama/Llama-Prompt-Guard-2-86M": 0.04,
    "gemini-3.8-flash": 3.75,
    "gemini-3.6-flash": 1.875,
    "gemini-3.5-flash-lite": 1.25,
    "gemini-3.1-flash-lite": 0.75,
}

IMAGE_TOKEN_COST = 1282

def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * input_prices[model] + output_tokens * output_prices[model]
    ) / 1_000_000