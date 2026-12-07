"""
STEP 6 - REASONING AND THE AGENT LOOP (Module 6, 60 minutes)
Workshop: Agentic AI for University Faculty

What we add in this step:
    The loop that turns our tools into an agent. The model now chooses its
    own steps, and repeats until the task is complete.

The ReAct pattern (Reasoning + Acting):
    Reason  -> what does the user want?
    Act     -> call a tool
    Observe -> read the tool result
    Reason again -> is more information needed?
    Respond -> give the final answer

Final test (from the workshop):
    python step6_agent.py "Find the attendance rule in the examination regulations, calculate the attendance of a student who attended 18 of 25 classes, and tell me whether the student meets the requirement."

The trace (tool calls and observations) is printed on the screen, so the
audience can follow every step.
"""
import json
import sys
from typing import Any

from dotenv import load_dotenv

from step2_model import gemini_request
from step5_tools import GEMINI_TOOLS, execute_tool

# A safety limit. Without it, a confused model could loop for a long time.
MAX_AGENT_STEPS = 6


def run_agent(user_question: str) -> str:
    """Run the Reason -> Act -> Observe loop and return the final answer."""
    # "contents" is the memory of this conversation. It grows every step.
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": [{"text": user_question}]}
    ]

    for step_number in range(1, MAX_AGENT_STEPS + 1):
        print(f"\n[Agent step {step_number}] Asking model...", file=sys.stderr)

        # REASON: the model reads everything so far and decides what to do.
        response_json = gemini_request(
            contents,
            generation_config={"temperature": 0.1, "maxOutputTokens": 2048},
            tools=GEMINI_TOOLS,
        )
        candidate = (response_json.get("candidates") or [{}])[0]
        model_content = candidate.get("content", {})
        parts = model_content.get("parts", [])

        # Keep the model's turn, so it remembers what it decided earlier.
        contents.append(model_content)

        function_calls = [p["functionCall"] for p in parts if "functionCall" in p]

        # RESPOND: no tool requested means the model has the final answer.
        if not function_calls:
            return "\n".join(p.get("text", "") for p in parts if "text" in p).strip()

        # ACT: run each tool the model asked for.
        response_parts = []
        for call in function_calls:
            name = call["name"]
            arguments = call.get("args", {})
            print(f"[Tool] {name}({json.dumps(arguments, ensure_ascii=False)})",
                  file=sys.stderr)
            try:
                result = execute_tool(name, arguments)
            except Exception as exc:
                # Pass the error back. The model may fix its input and retry.
                result = {"error": str(exc)}

            # OBSERVE: show the result in the trace.
            print(f"[Observation] {result}", file=sys.stderr)
            response_parts.append({
                "functionResponse": {"name": name, "response": {"result": result}}
            })

        # Tool results go back to the model as a user turn. Then the loop
        # repeats, and the model reasons again with the new information.
        contents.append({"role": "user", "parts": response_parts})

    return ("I stopped after the maximum number of tool steps. "
            "Please narrow the request or ask one question at a time.")


if __name__ == "__main__":
    # Load the settings (API key, Qdrant address) from the .env file, if present.
    load_dotenv()
    if len(sys.argv) < 2:
        print('Usage: python step6_agent.py "your question"')
        sys.exit(1)
    print("\nAssistant:\n" + run_agent(" ".join(sys.argv[1:])))
