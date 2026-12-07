"""
STEP 5 - TOOLS AND FUNCTION CALLING (Module 5, 45 minutes)
Workshop: Agentic AI for University Faculty

What we add in this step:
    An attendance calculator and a marks calculator, and the descriptions
    (function declarations) that let Gemini ask for them.

Why a calculator? Language models can make arithmetic mistakes. A normal
Python function always gives the same correct result. So the model decides
WHEN to calculate, and Python does the calculation.

How function calling works:
    1. We describe our tools to the model in JSON.
    2. The model replies with a "functionCall" (name + arguments).
    3. OUR code runs the function. The model never runs code itself.
    4. We send the result back, and the model writes the final answer.

Run (one round of function calling, to see the idea):
    export GEMINI_API_KEY="YOUR_KEY"
    python step5_tools.py "A student attended 18 of 25 classes and the rule is 75 percent. Do they qualify?"
"""
import json
import sys
from typing import Any

from dotenv import load_dotenv

from step2_model import gemini_request
from step3_embeddings import search_policy


# ---------------------------------------------------------------------------
# THE TOOLS (ordinary Python functions)
# ---------------------------------------------------------------------------
def calculate_attendance(attended: float, total: float,
                         required_percentage: float) -> dict[str, Any]:
    """Calculate attendance percentage and compare it with the required one."""
    # Validate the inputs first. Wrong inputs must give a clear error.
    if total <= 0:
        raise ValueError("Total classes must be greater than zero.")
    if attended < 0 or attended > total:
        raise ValueError("Attended classes must be between 0 and total.")
    if not 0 <= required_percentage <= 100:
        raise ValueError("Required percentage must be between 0 and 100.")

    percentage = (attended / total) * 100
    return {
        "attended": attended,
        "total": total,
        "attendance_percentage": round(percentage, 2),
        "required_percentage": required_percentage,
        # The comparison uses the exact value, not the rounded one.
        "meets_requirement": percentage >= required_percentage,
    }


def calculate_marks(obtained: float, maximum: float,
                    pass_percentage: float) -> dict[str, Any]:
    """Calculate marks percentage and compare it with the pass percentage."""
    if maximum <= 0:
        raise ValueError("Maximum marks must be greater than zero.")
    if obtained < 0 or obtained > maximum:
        raise ValueError("Obtained marks must be between 0 and maximum.")
    if not 0 <= pass_percentage <= 100:
        raise ValueError("Pass percentage must be between 0 and 100.")

    percentage = (obtained / maximum) * 100
    return {
        "obtained": obtained,
        "maximum": maximum,
        "percentage": round(percentage, 2),
        "pass_percentage": pass_percentage,
        "passed": percentage >= pass_percentage,
    }


# ---------------------------------------------------------------------------
# TOOL DESCRIPTIONS FOR THE MODEL
# ---------------------------------------------------------------------------
# The model cannot see our Python code. It only reads these descriptions, so
# the names and descriptions must be clear. This is also a kind of prompting.
FUNCTION_DECLARATIONS = [
    {
        "name": "search_policy",
        "description": ("Search university handbook, syllabus and examination "
                        "regulation documents. Use for policy questions."),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "question": {"type": "STRING",
                             "description": "The policy question to search for."}
            },
            "required": ["question"],
        },
    },
    {
        "name": "calculate_attendance",
        "description": ("Calculate attendance percentage and compare it with a "
                        "policy threshold. Do not invent the threshold."),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "attended": {"type": "NUMBER"},
                "total": {"type": "NUMBER"},
                "required_percentage": {"type": "NUMBER"},
            },
            "required": ["attended", "total", "required_percentage"],
        },
    },
    {
        "name": "calculate_marks",
        "description": ("Calculate marks percentage and compare it with a "
                        "provided pass threshold."),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "obtained": {"type": "NUMBER"},
                "maximum": {"type": "NUMBER"},
                "pass_percentage": {"type": "NUMBER"},
            },
            "required": ["obtained", "maximum", "pass_percentage"],
        },
    },
]
GEMINI_TOOLS = [{"function_declarations": FUNCTION_DECLARATIONS}]


def execute_tool(name: str, arguments: dict[str, Any]) -> Any:
    """
    Run the tool that the model asked for.

    This is an allow-list: only the three names below can run. If the model
    asks for anything else, we refuse. This is a basic safety measure.
    """
    if name == "search_policy":
        return search_policy(**arguments)
    if name == "calculate_attendance":
        return calculate_attendance(**arguments)
    if name == "calculate_marks":
        return calculate_marks(**arguments)
    return {"error": f"Tool '{name}' is not allowed."}


# ---------------------------------------------------------------------------
# ONE ROUND OF FUNCTION CALLING
# ---------------------------------------------------------------------------
def single_tool_round(question: str) -> str:
    """
    Ask the model, run at most one round of tools, and return the answer.

    This is not yet an agent, because it does not loop. Step 6 adds the loop.
    """
    contents = [{"role": "user", "parts": [{"text": question}]}]
    first = gemini_request(contents, tools=GEMINI_TOOLS)
    print(first)

    model_content = (first.get("candidates") or [{}])[0].get("content", {})
    parts = model_content.get("parts", [])
    calls = [p["functionCall"] for p in parts if "functionCall" in p]

    # If the model asked for no tool, its text is already the answer.
    if not calls:
        return "\n".join(p.get("text", "") for p in parts if "text" in p).strip()

    # Otherwise run every requested tool and collect the results.
    results = []
    for call in calls:
        print(f"[Tool] {call['name']}({json.dumps(call.get('args', {}))})",
              file=sys.stderr)
        try:
            result = execute_tool(call["name"], call.get("args", {}))
        except Exception as exc:  # send the error back so the model can react
            result = {"error": str(exc)}
        results.append({"functionResponse": {"name": call["name"],
                                             "response": {"result": result}}})

    # Send the model's own turn and our tool results back for the final text.
    contents.append(model_content)
    contents.append({"role": "user", "parts": results})
    second = gemini_request(contents, tools=GEMINI_TOOLS)
    final_parts = (second.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "\n".join(p.get("text", "") for p in final_parts if "text" in p).strip()


if __name__ == "__main__":
    # Load the settings (API key, Qdrant address) from the .env file, if present.
    load_dotenv()
    if len(sys.argv) < 2:
        print('Usage: python step5_tools.py "your question"')
        sys.exit(1)
    print(single_tool_round(" ".join(sys.argv[1:])))
