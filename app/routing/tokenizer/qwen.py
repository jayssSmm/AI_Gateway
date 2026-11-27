from transformers import AutoTokenizer

def count_token_qwen(input: str, model: str = "Qwen/Qwen3.8-27B") -> int:
    qwen = AutoTokenizer.from_pretrained(model)
    tokens = qwen.encode(input)

    return len(tokens)

IMAGE_TOKEN_COST = 2048

if __name__ == "__main__":
    text = "Explain cost-based LLM routing."

    print("Qwen/Qwen3.8-27B tokens =", count_token_qwen(text))