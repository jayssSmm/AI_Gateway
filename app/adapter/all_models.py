import asyncio
from pprint import pprint
from typing import Any

from app.adapter.groq_client import create_groq_client


async def list_models() -> list[dict[str, Any]]:
    client = create_groq_client()
    try:
        response = await client.models.list()
        return [model.model_dump() for model in response.data]
    finally:
        await client.close()


def main() -> None:
    pprint(asyncio.run(list_models()), sort_dicts=False, width=100)


if __name__ == "__main__":
    main()