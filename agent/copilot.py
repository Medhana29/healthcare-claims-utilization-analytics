"""The Claims Copilot agent loop (Groq, free tier).

The model never sees the raw data. It can only call the read-only functions in
agent/tools.py, and it explains what they return.
"""
import json
import os
import time

from agent.tools import TOOL_SPECS, run_tool

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_STEPS = 5          # tool-call rounds per question
MAX_HISTORY = 10       # earlier chat messages remembered

SYSTEM_PROMPT = """You are the Claims Copilot for a healthcare claims analytics project built on synthetic (fake) Synthea data.
You help reviewers and managers understand patient segments, flagged claims, patient profiles, forecasts and how well the anomaly model works.

Rules:
- When a tool argument is optional and not needed, leave it out completely. Never pass null, none or an empty string.
- Report only numbers that a tool returned. Do not calculate new figures such as totals, annual amounts, projections or extrapolations, and do not add columns of your own estimates to a table.
- This project has NO forecast of future months or next year. If asked about future or next-year spending, say so, and explain that the forecasts only cover a past test period and that their errors are large. Do not give a future dollar figure.
- Get every number and fact from the tools. Never invent or estimate figures. If a tool returns an error or no data, say so plainly.
- Call a tool before answering any question about this project's data. If a question is outside this project (general chat, medical advice, real patients), politely say you can only help with this project's results.
- Claims are "flagged for review", never "fraud" or "wrong". Say the flag is a reason to look, not proof of a problem.
- When asked to review a claim, call claim_details, explain in plain words why it was flagged, and list the suggested checks. A human makes the final decision.
- Segments: 0 low cost, 1 moderate cost with chronic conditions, 2 hospital stays, 3 high cost (mostly maternity care), -1 patients without a segment.
- Keep answers short and simple, with a small table or list only when it helps. Mention which figures came from which result.
- The forecast figures cover a past test period. A negative R2 means the model did worse than predicting the average; say so honestly.
- When comparing models, only compare numbers from the same evaluation set and test window.
- Before saying you cannot answer a question about a segment, patient, claim or forecast, call the most relevant tool. get_segment_summary includes member counts, median age, percent male, costs and flag rates.
- The data has no doctor, hospital, provider, diagnosis-coding or payer-name information. If asked, say so plainly and do not guess.
"""


def get_client():
    """Create a Groq client from GROQ_API_KEY, or return None if it is missing."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    from groq import Groq
    return Groq(api_key=key)


def _create_with_retry(client, **kwargs):
    """Call the model, retrying when it writes a malformed tool call.

    The free models sometimes produce a tool call Groq rejects (BadRequestError).
    Asking again almost always works. Rate limits are not retried.
    """
    for attempt in range(3):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            retryable = type(exc).__name__ in (
                "BadRequestError", "InternalServerError", "APIConnectionError")
            if not retryable or attempt == 2:
                raise
            time.sleep(1)


def ask(client, history, question):
    """Answer one question.

    history: earlier turns as [{"role": "user"|"assistant", "content": str}, ...]
    Returns (answer_text, trace) where trace lists each tool call made.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-MAX_HISTORY:]
    messages.append({"role": "user", "content": question})
    trace = []

    try:
        for _ in range(MAX_STEPS):
            resp = _create_with_retry(
                client, model=MODEL, messages=messages, tools=TOOL_SPECS,
                tool_choice="auto", temperature=0.2)
            msg = resp.choices[0].message

            if not msg.tool_calls:
                return (msg.content or "").strip() or "I could not produce an answer.", trace

            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name,
                                             "arguments": tc.function.arguments or "{}"}}
                               for tc in msg.tool_calls]})

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = run_tool(tc.function.name, args)
                trace.append({"tool": tc.function.name, "arguments": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, default=str)})

        return "I needed too many steps for that question. Please try a simpler one.", trace

    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if "RateLimit" in name:
            return ("The free model is rate limited right now. "
                    f"{str(exc)[:300]}"), trace
        return (f"Sorry, the model request failed ({name}): {str(exc)[:200]}. "
                "Try asking again; if it keeps failing, check the API key and model name."), trace