"""Minimal Gemini call: load .env, send one prompt, print the reply."""
import os

import requests
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY (and optional GEMINI_MODEL) from .env

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise SystemExit("GEMINI_API_KEY is not set. Add it to .env")

model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

prompt = "In one sentence, what is a hallucination in an LLM?"

response = requests.post(
    url,
    params={"key": api_key},
    json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
    timeout=90,
)
if not response.ok:
    raise SystemExit(f"Gemini HTTP {response.status_code}: {response.text}")

parts = response.json()["candidates"][0]["content"]["parts"]
print("".join(p.get("text", "") for p in parts))
