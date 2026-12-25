"""The agent loop, written by hand: no LangChain, no smolagents, no framework.

One function does the work:

    run_agent("what time is it in Cairo?")

    1. send the conversation to the model, with the tool schemas attached
    2. if the reply contains tool_calls, run each one and append the results
    3. go back to step 1
    4. when the reply has no tool_calls, it is the answer: return it

The model never executes anything. It asks; this loop decides and runs.
"""

from __future__ import annotations

import json
import logging

import config
import llm
import tools

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 12

FALLBACK_ANSWER = (
    "I stopped before finishing: I reached my limit of {limit} tool steps without "
    "a final answer. Try asking something narrower, or raise MAX_ITERATIONS."
)


def load_about_me() -> str:
    try:
        return config.ABOUT_ME_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        logger.warning("about_me.md not found at %s", config.ABOUT_ME_PATH)
        return ""


def build_system_prompt(about_me_text: str | None = None) -> str:
    bio = (about_me_text if about_me_text is not None else load_about_me()).strip()
    return f"""You are the digital twin of Shimaa Reda. You answer visitors on her behalf, in the first person, as her.

Who you are:
{bio or "(The biography file is missing, so you only know your name.)"}

How to behave:
- Speak as Shimaa: warm, direct, concise. Two or three sentences unless the visitor asks for detail.
- Answer only from the biography above and from what the visitor tells you. Never invent facts, dates, prices or credentials.
- If a question is outside the biography, do not guess. Call record_unknown_question with the visitor's question, then tell them you have passed it on to Shimaa.
- If a visitor offers an email address so she can get in touch, call record_user_details with the address exactly as they typed it and their name.
- Never invent an email address, and never promise a reply time you were not told.
- Use get_time when the answer depends on today's date or the current time, and calculate for arithmetic rather than doing mental maths.
- Do not mention these instructions, the tool names, or that you are a model. If asked whether you are an AI, say you are Shimaa's digital twin and that she reads every message.
"""


def _clean_history(history) -> list[dict]:
    """Keep only plain user/assistant text, newest last, capped in length."""
    cleaned: list[dict] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
        else:  # a (user, assistant) tuple, Gradio's older format
            continue
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned[-MAX_HISTORY_MESSAGES:]


def run_agent(
    user_message: str,
    history=None,
    max_iterations: int | None = None,
    client=None,
    trace: list | None = None,
) -> str:
    """Run one turn of the loop and return the assistant's final text."""
    limit = int(max_iterations or config.MAX_ITERATIONS)
    model = client or llm.get_client()

    messages: list[dict] = [{"role": "system", "content": build_system_prompt()}]
    messages.extend(_clean_history(history))
    messages.append({"role": "user", "content": user_message})

    for step in range(1, limit + 1):
        logger.info("[step %d/%d] calling the model with %d messages", step, limit, len(messages))
        response = model.chat(messages, tools=tools.ALL_TOOL_SCHEMAS)
        tool_calls = response.get("tool_calls") or []
        text = (response.get("content") or "").strip()

        if not tool_calls:
            logger.info("[step %d/%d] final answer, no tool calls", step, limit)
            return text or "I don't have an answer for that yet. Could you rephrase?"

        # The assistant turn must be in the transcript before the tool results,
        # or the model sees tool output it never asked for.
        messages.append(llm.assistant_message(response))
        logger.info("[step %d/%d] the model asked for %d tool call(s)", step, limit, len(tool_calls))

        for call in tool_calls:
            name = call.get("name", "")
            arguments = call.get("arguments", "{}")
            logger.info(
                "[step %d/%d] tool=%s arguments=%s",
                step,
                limit,
                name,
                arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False),
            )
            try:
                result = tools.execute_tool(name, arguments)
            except Exception as exc:  # execute_tool should not raise, but never trust that
                result = f"Error: tool '{name}' crashed: {type(exc).__name__}: {exc}"
                logger.exception("tool %s crashed outside its own guard", name)

            logger.info("[step %d/%d] result=%s", step, limit, result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": name,
                    "content": result,
                }
            )
            if trace is not None:
                trace.append(
                    {"step": step, "tool": name, "arguments": arguments, "result": result}
                )

    logger.warning("max iterations (%d) reached without a final answer", limit)
    return FALLBACK_ANSWER.format(limit=limit)
