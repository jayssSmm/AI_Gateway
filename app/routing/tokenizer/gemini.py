from functools import lru_cache

from google import genai
from dotenv import load_dotenv

load_dotenv()

@lru_cache(maxsize=1)
def _client():
    return genai.Client()

models = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

def count_token_gemini(input: str, model: str) -> int:
    response = _client().models.count_tokens(
        model=model,
        contents=input
    )

    return response.total_tokens


if __name__ == "__main__":
    text = "Explain cost-based LLM routing."

    for model in models:
        print(f"{model} tokens =", count_token_gemini(text, model))