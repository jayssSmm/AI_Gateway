from functools import lru_cache

from transformers import AutoTokenizer

@lru_cache(maxsize=None)
def _tokenizer_for(model: str):
    return AutoTokenizer.from_pretrained(model)


def count_token_qwen(input: str, model: str = "Qwen/Qwen3.8-27B") -> int:
    return len(_tokenizer_for(model).encode(input))


if __name__ == "__main__":
    text = "Explain cost-based LLM routing."

    print("Qwen/Qwen3.8-27B tokens =", count_token_qwen(text))