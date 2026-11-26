import requests
import os
from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

url = "https://api.groq.com/openai/v1/models"

headers = {
    "Authorization": f"Bearer {api_key}"
}

response = requests.get(url, headers=headers)

print(f"Status Code: {response.status_code}")
pprint(response.json(), sort_dicts=False, width=100)