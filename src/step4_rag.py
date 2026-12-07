"""
STEP 4 - RETRIEVAL AUGMENTED GENERATION, RAG (Module 4, 55 minutes)
Workshop: Agentic AI for University Faculty

What we add in this step:
    The assistant now answers a question from the indexed documents and
    shows the sources behind the answer.

The RAG flow, using the pieces we already built:
    question -> search (step 3) -> put passages in the prompt -> Gemini (step 2)
             -> answer with citations

Run:
    export GEMINI_API_KEY="YOUR_KEY"
    python step4_rag.py "What does the exam policy say about missed exams?"
"""
import sys
from typing import Any

from dotenv import load_dotenv

from step2_model import gemini_text
from step3_embeddings import search_policy


def format_context(passages: list[dict[str, Any]]) -> str:
    """
    Turn the retrieved passages into one text block for the prompt.

    Each passage starts with its label, file name and section, for example
    "[1] Source: handbook.md, section: Leave". The model uses these labels to cite.
    """
    if not passages:
        return "No relevant passages were retrieved."
    blocks = [
        f"{item['citation']} Source: {item['source']}, section: {item['section']}\n{item['text']}"
        for item in passages
    ]
    return "\n\n".join(blocks)


def answer_with_rag(question: str) -> str:
    """Retrieve, inject the context, generate, and add a source list."""
    # 1. Retrieve: find the passages closest in meaning to the question.
    passages = search_policy(question)

    # 2. Inject context: place the passages inside the prompt.
    context = format_context(passages)
    prompt = f"""
Answer the question using only the reference passages below.

QUESTION:
{question}

REFERENCE PASSAGES:
{context}

RESPONSE RULES:
- Cite each policy claim with the passage label, e.g. [1].
- If the passages do not support an answer, say so explicitly.
- Do not infer missing policy details.
- Keep the answer concise.
"""
    # 3. Generate: the model writes the answer from the given passages only.
    answer = gemini_text(prompt)

    # 4. Cite: we add the source list ourselves, in code. This way the
    #    citations are always correct and are not left to the model.
    if passages:
        lines = [f"{p['citation']} {p['source']}, section: {p['section']}" for p in passages]
        answer += "\n\nSources:\n" + "\n".join(lines)
    return answer


if __name__ == "__main__":
    # Load the settings (API key, Qdrant address) from the .env file, if present.
    load_dotenv()
    if len(sys.argv) < 2:
        print('Usage: python step4_rag.py "your question"')
        sys.exit(1)
    print(answer_with_rag(" ".join(sys.argv[1:])))
