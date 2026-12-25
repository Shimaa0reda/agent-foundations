"""Configuration for the Week 7 digital-twin agent.

Everything that changes between machines lives here and is read from the
environment, so the same code runs locally, on Hugging Face Spaces, or behind
an OpenAI-compatible endpoint. Nothing secret is ever written in this file.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # optional: load a local .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is a convenience, not a requirement
    pass

BASE_DIR = Path(__file__).resolve().parent


def _env(name: str, default: str = "") -> str:
    """Read an environment variable, treating empty strings as unset."""
    return (os.getenv(name) or "").strip() or default


# --- Model client -----------------------------------------------------------
# "hf" uses huggingface_hub.InferenceClient (works inside Spaces with HF_TOKEN).
# "openai" uses any OpenAI-compatible endpoint (OpenAI, Together, Groq, Ollama).
MODEL_BACKEND = _env("MODEL_BACKEND", "").lower()  # auto-detected when empty

HF_MODEL_ID = _env("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = _env("HF_TOKEN") or _env("HUGGINGFACEHUB_API_TOKEN")

OPENAI_API_KEY = _env("OPENAI_API_KEY")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL", "")  # empty = official OpenAI API
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-4o-mini")

MAX_TOKENS = int(_env("MAX_TOKENS", "1024"))
TEMPERATURE = float(_env("TEMPERATURE", "0.3"))

# --- Agent behaviour --------------------------------------------------------
MAX_ITERATIONS = int(_env("MAX_ITERATIONS", "8"))

# --- Push notifications -----------------------------------------------------
# With NTFY_TOPIC set, notifications go to https://<NTFY_SERVER>/<topic>.
# Without it, they are printed to the console instead.
NTFY_TOPIC = _env("NTFY_TOPIC")
NTFY_SERVER = _env("NTFY_SERVER", "https://ntfy.sh")

# --- Storage ----------------------------------------------------------------
# On Spaces, /data survives restarts when persistent storage is enabled.
DATA_DIR = Path(_env("DATA_DIR", str(BASE_DIR / "data")))
USER_DETAILS_PATH = DATA_DIR / "user_details.json"
UNKNOWN_QUESTIONS_PATH = DATA_DIR / "unknown_questions.json"

# --- Content ----------------------------------------------------------------
ABOUT_ME_PATH = Path(_env("ABOUT_ME_PATH", str(BASE_DIR / "about_me.md")))

LOG_LEVEL = _env("LOG_LEVEL", "INFO").upper()
