import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def create_groq_client(api_key: str | None = None) -> AsyncOpenAI:
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set (check your .env location)")
    return AsyncOpenAI(api_key=key, base_url=GROQ_BASE_URL)
