from transformers import AutoTokenizer

models = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-safeguard-20b",
]

tokenizers = {
    model: AutoTokenizer.from_pretrained(model)
    for model in models
}

def count_token_oss(input: str, model: str) -> int:
    tokenizer = tokenizers[model]
    tokens = tokenizer.encode(input)

    return len(tokens)

if __name__ == "__main__":
    text = "Explain cost-based LLM routing."

    print("openai/gpt-oss-120b tokens =", count_token_oss(text, "openai/gpt-oss-120b"))
    print("openai/gpt-oss-20b tokens =", count_token_oss(text, "openai/gpt-oss-20b"))
    print("openai/gpt-oss-safeguard-20b tokens =", count_token_oss(text, "openai/gpt-oss-safeguard-20b"))