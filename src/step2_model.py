"""
STEP 2 - FOUNDATION MODELS (Module 2, 35 minutes)
Workshop: Agentic AI for University Faculty

What we add in this step:
    The first call to a model (Gemini) and a structured (JSON) output.

This step builds on step 1. It re-uses SYSTEM_INSTRUCTION from there.
We call the Gemini REST API directly with the "requests" library, so that
faculty can see exactly what is sent and what comes back. No SDK is needed.

Run:
    export GEMINI_API_KEY="YOUR_KEY"      # PowerShell: $env:GEMINI_API_KEY="YOUR_KEY"
    python step2_model.py --ask "What is a hallucination in an LLM?"
    python step2_model.py --classify "A student attended 18 of 25 classes. Does the student meet the rule?"
"""
import argparse
import json
import os
from typing import Any

import requests
from dotenv import load_dotenv

from step1_prompting import SYSTEM_INSTRUCTION

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
# Settings are read from environment variables (or from the .env file) at the
# time of use, not at import time. This matters because load_dotenv() runs
# inside main(), which is after all the imports are finished.
# Never type the API key inside the code. The file may be shared by mistake.
def gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "")


def gemini_url() -> str:
    # The model name can be changed in .env without editing this file.
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return (f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{model}:generateContent")


# ---------------------------------------------------------------------------
# THE BASIC MODEL CALL
# ---------------------------------------------------------------------------
def gemini_request(
    contents: list[dict[str, Any]],
    generation_config: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """
    Send one request to Gemini and return the full JSON response.

    contents          : the conversation so far (a list of user/model turns).
    generation_config : model settings such as temperature and output length.
    tools             : function declarations (used from step 5 onwards).

    Documentation for this API call (read these for every field used below):
        generateContent method : https://ai.google.dev/api/generate-content
        Text generation guide  : https://ai.google.dev/gemini-api/docs/text-generation
        System instructions    : https://ai.google.dev/gemini-api/docs/system-instructions

    The shape of "contents", explained:
        contents = [
            {"role": "user",  "parts": [{"text": "Hello"}]},
            {"role": "model", "parts": [{"text": "Hi, how can I help?"}]},
            {"role": "user",  "parts": [{"text": "What is the exam policy?"}]},
        ]

        role  : tells Gemini WHO wrote this turn. There are two values.
                "user"  = the person (or our program) talking to the model.
                "model" = the earlier replies of Gemini itself.
                Gemini has no memory between calls. So to continue a
                conversation, we send the full list of turns every time.
                (The system instruction is separate. It is not a role here.)

        parts : the content of ONE turn. It is a list, because a single turn
                can hold more than one piece. A piece can be:
                {"text": "..."}              plain text
                {"functionCall": {...}}      the model asks us to run a tool
                {"functionResponse": {...}}  we send back the tool's result
                In steps 1 to 4, each turn has only one text part. From
                step 5, when we add tools, a turn may have several parts.
    """
    api_key = gemini_api_key()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before calling Gemini.")

    payload: dict[str, Any] = {
        # The system instruction tells the model how to behave in every turn.
        # It has "parts" like a normal turn, but no "role" is needed.
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": contents,
        # Temperature controls randomness. A low value (0.2) gives steady and
        # factual answers, which is what we want for policy questions.
        # Note: Gemini 2.5 models also use some of these tokens for internal
        # thinking, so we keep the limit generous.
        "generationConfig": generation_config or {
            "temperature": 0.2,
            "maxOutputTokens": 2048,
        },
    }
    if tools:
        payload["tools"] = tools

    response = requests.post(
        gemini_url(),
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=90,
    )
    # Show the real error text from the server. It helps in debugging.
    if not response.ok:
        raise RuntimeError(f"Gemini HTTP {response.status_code}: {response.text}")
    return response.json()


def extract_text(response_json: dict[str, Any]) -> str:
    """Pick out the plain text from the (nested) Gemini response."""
    candidates = response_json.get("candidates") or [{}]
    parts = candidates[0].get("content", {}).get("parts", [])
    # The reply has the same structure as our request: a candidate holds a
    # "content" (with role "model"), and the content holds a list of "parts".
    # A reply may have many parts. We join only the parts that contain text.
    return "\n".join(part.get("text", "") for part in parts if "text" in part).strip()


def gemini_text(prompt: str) -> str:
    """A simple one-turn call: send one question, receive one text answer."""
    data = gemini_request([{"role": "user", "parts": [{"text": prompt}]}])
    return extract_text(data)


# ---------------------------------------------------------------------------
# STRUCTURED OUTPUT
# ---------------------------------------------------------------------------
def structured_output_demo(question: str) -> dict[str, Any]:
    """
    Ask Gemini to return JSON that follows a fixed schema.

    Free text is hard for a program to read. JSON with fixed fields is easy.
    This is the same idea that later makes function calling possible.
    """
    # The schema lists every field, its type, and which fields are compulsory.
    # It follows the OpenAPI "Schema" format used by Gemini. The allowed types
    # are STRING, NUMBER, INTEGER, BOOLEAN, ARRAY and OBJECT. An "enum" limits
    # a string to a fixed list of values.
    # Documentation:
    #   Structured output guide : https://ai.google.dev/gemini-api/docs/structured-output
    #   Schema reference        : https://ai.google.dev/api/caching#Schema
    schema = {
        "type": "OBJECT",
        "properties": {
            "intent": {
                "type": "STRING",
                "enum": ["policy_question", "attendance_calculation",
                         "marks_calculation", "combined", "other"],
            },
            "needs_document_search": {"type": "BOOLEAN"},
            "needs_calculation": {"type": "BOOLEAN"},
            "missing_information": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["intent", "needs_document_search",
                     "needs_calculation", "missing_information"],
    }
    data = gemini_request(
        [{
            "role": "user",
            "parts": [
                {
                    "text": "Classify this request. Return only the required fields: "
                        + question
                }
            ]
        }],
        generation_config={
            "temperature": 0,                          # no randomness for classification
            "responseMimeType": "application/json",    # ask for JSON output
            "responseSchema": schema,                  # and force our schema
        },
    )
    return json.loads(extract_text(data))


# ---------------------------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------------------------
def main() -> None:
    # Load the settings (API key, Qdrant address) from the .env file, if present.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Step 2: first model call")
    parser.add_argument("--ask", type=str, help="Ask a plain question.")
    parser.add_argument("--classify", type=str, help="Get a structured JSON answer.")
    args = parser.parse_args()

    if args.ask:
        print(gemini_text(args.ask))
    elif args.classify:
        print(json.dumps(structured_output_demo(args.classify), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
