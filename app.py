"""Part 4 - the public face: a Gradio chat UI, ready for Hugging Face Spaces.

Run locally:      python app.py
On Spaces:        this file is the Space's app_file; demo.launch() is called below.
"""

from __future__ import annotations

import inspect
import logging

import gradio as gr

import config
import llm
from agent import run_agent

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("app")

TITLE = "Shimaa's Digital Twin"
DESCRIPTION = (
    "Ask me about my teaching, my research, or what I am working on. "
    "If I cannot answer, I will pass the question on to me - the real one."
)
EXAMPLES = [
    "What do you teach at Cairo University?",
    "What is your research about?",
    "What time is it in Cairo right now?",
    "If I read 45 pages a day, how many days for a 720-page book?",
]


def _history_to_messages(history) -> list[dict]:
    """Gradio gives [{"role": ..., "content": ...}, ...]; keep only plain text."""
    messages: list[dict] = []
    for item in history or []:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                messages.append({"role": item["role"], "content": content})
    return messages


def respond(message: str, history) -> str:
    """ChatInterface callback: one user turn in, one assistant turn out."""
    text = (message or "").strip()
    if not text:
        return "Ask me anything about my work and I will do my best."
    try:
        return run_agent(text, history=_history_to_messages(history))
    except llm.ModelError as exc:
        logger.error("model error: %s", exc)
        return (
            "I cannot reach my model right now. "
            f"({exc}) If you are the owner: check that HF_TOKEN or OPENAI_API_KEY "
            "is set in this Space's Secrets, then restart the Space."
        )
    except Exception as exc:  # never leave the visitor with a stack trace
        logger.exception("unexpected failure while answering")
        return f"Something went wrong on my side ({type(exc).__name__}). Please try again."


def build_demo() -> gr.ChatInterface:
    """Build the chat UI. Works on Gradio 5 and 6: 6 dropped the `type` argument
    because the messages format became the only one, so we pass it only when the
    installed version still accepts it."""
    kwargs = {
        "fn": respond,
        "title": TITLE,
        "description": DESCRIPTION,
        "examples": EXAMPLES,
        "textbox": gr.Textbox(
            placeholder="Ask about my teaching or research...",
            container=False,
            scale=7,
        ),
        "cache_examples": False,
    }
    if "type" in inspect.signature(gr.ChatInterface.__init__).parameters:
        kwargs["type"] = "messages"
    return gr.ChatInterface(**kwargs)


demo = build_demo()


if __name__ == "__main__":
    demo.launch()
