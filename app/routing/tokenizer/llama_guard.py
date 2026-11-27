from transformers import AutoTokenizer

def count_token_llama(
    input: str,
    model: str = "meta-llama/Llama-Prompt-Guard-2-86M"
) -> int:

    tokenizer = AutoTokenizer.from_pretrained(
        model,
        token=True
    )

    return len(tokenizer.encode(input))


if __name__ == "__main__":
    text = "Explain cost-based LLM routing."

    print(
        "Llama Prompt Guard tokens =",
        count_token_llama(text)
    )