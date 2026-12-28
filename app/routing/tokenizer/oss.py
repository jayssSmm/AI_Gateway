from functools import lru_cache

from transformers import AutoTokenizer


@lru_cache(maxsize=None)
def _tokenizer_for(model: str):
    return AutoTokenizer.from_pretrained(model)


def count_token_oss(input: str, model: str) -> int:
    return len(_tokenizer_for(model).encode(input))

if __name__ == "__main__":
    text = "Explain cost-based LLM routing."

    print("openai/gpt-oss-120b tokens =", count_token_oss(text, "openai/gpt-oss-120b"))
    print("openai/gpt-oss-20b tokens =", count_token_oss(text, "openai/gpt-oss-20b"))
    print("openai/gpt-oss-safeguard-20b tokens =", count_token_oss(text, "openai/gpt-oss-safeguard-20b"))