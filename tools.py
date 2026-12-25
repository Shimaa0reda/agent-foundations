"""Tools: hand-written JSON schemas, safe implementations, and a DISPATCH table.

Design rules (from the Week 7 brief):
  * Schemas are written by hand: no decorators, no framework.
  * DISPATCH maps a tool name to a Python function. An unknown name returns an
    error string. It never falls back to globals()[name].
  * calculate() never calls eval(). It walks the AST with a whitelisted set of
    operators and rejects everything else.
  * Every tool returns a string, so a failure is something the model can read
    and recover from instead of an exception that kills the loop.
"""

from __future__ import annotations

import ast
import json
import logging
import operator
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Part 1 - JSON schemas, written by hand
# ---------------------------------------------------------------------------

GET_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": (
            "Return the current local date and time in a given timezone. "
            "Use it whenever the answer depends on what time or day it is now."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": (
                        "IANA timezone name, for example 'Africa/Cairo', "
                        "'Europe/London' or 'America/New_York'."
                    ),
                }
            },
            "required": ["timezone"],
            "additionalProperties": False,
        },
    },
}

CALCULATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression and return the result. "
            "Supports + - * / // % ** and parentheses. No variables or functions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A plain arithmetic expression, for example '(1200 * 0.15) + 40'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

RECORD_USER_DETAILS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "record_user_details",
        "description": (
            "Save the email address and name of a visitor who wants to stay in "
            "touch, and notify the owner of this digital twin. Use it only when "
            "the visitor has actually given you their email address."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "email": {
                    "type": "string",
                    "description": "The visitor's email address, exactly as they typed it.",
                },
                "name": {
                    "type": "string",
                    "description": "The visitor's name. Use 'unknown' if they did not give one.",
                },
            },
            "required": ["email", "name"],
            "additionalProperties": False,
        },
    },
}

RECORD_UNKNOWN_QUESTION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "record_unknown_question",
        "description": (
            "Save a question the twin could not answer from the biography, and "
            "notify the owner. Use it instead of guessing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The visitor's question, in their own words.",
                }
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
}

# Part 1 needs two tools; Part 3 adds the twin's two.
PART1_TOOL_SCHEMAS = [GET_TIME_SCHEMA, CALCULATE_SCHEMA]
TWIN_TOOL_SCHEMAS = [RECORD_USER_DETAILS_SCHEMA, RECORD_UNKNOWN_QUESTION_SCHEMA]
ALL_TOOL_SCHEMAS = PART1_TOOL_SCHEMAS + TWIN_TOOL_SCHEMAS


# ---------------------------------------------------------------------------
# Tool 1 - get_time
# ---------------------------------------------------------------------------

COMMON_TIMEZONES = (
    "Africa/Cairo, Europe/London, Europe/Berlin, America/New_York, "
    "America/Los_Angeles, Asia/Dubai, Asia/Tokyo, UTC"
)


def get_time(timezone: str = "UTC") -> str:
    """Current local time in an IANA timezone."""
    zone_name = (timezone or "").strip()
    if not zone_name:
        return "Error: get_time needs a timezone, for example 'Africa/Cairo'."
    try:
        zone = ZoneInfo(zone_name)
    except (ZoneInfoNotFoundError, ValueError):
        return (
            f"Error: unknown timezone '{zone_name}'. "
            f"Use an IANA name such as {COMMON_TIMEZONES}."
        )
    now = datetime.now(zone)
    abbreviation = now.tzname() or ""
    return (
        f"{now.strftime('%Y-%m-%d %H:%M:%S')} {abbreviation} "
        f"({now.strftime('%A')}) in {zone_name}"
    )


# ---------------------------------------------------------------------------
# Tool 2 - calculate, with an AST whitelist instead of eval()
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPRESSION_CHARS = 200
_MAX_POWER_EXPONENT = 100
_MAX_RESULT_MAGNITUDE = 1e100


def _check_magnitude(value):
    if isinstance(value, complex):
        raise ValueError("the result is not a real number")
    if abs(value) > _MAX_RESULT_MAGNITUDE:
        raise ValueError("the result is too large to be useful")
    return value


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{value!r} is not a number")
        return value

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ValueError(f"operator '{op_type.__name__}' is not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if op_type is ast.Pow and abs(right) > _MAX_POWER_EXPONENT:
            raise ValueError(f"exponent above {_MAX_POWER_EXPONENT} is not allowed")
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ValueError("division by zero")
        return _check_magnitude(_BIN_OPS[op_type](left, right))

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ValueError(f"operator '{op_type.__name__}' is not allowed")
        return _check_magnitude(_UNARY_OPS[op_type](_eval_node(node.operand)))

    raise ValueError(f"'{type(node).__name__}' is not allowed in an expression")


def _format_number(value) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def calculate(expression: str = "") -> str:
    """Evaluate an arithmetic expression without eval()."""
    text = (expression or "").strip()
    if not text:
        return "Error: calculate needs an expression, for example '2 + 3 * 4'."
    if len(text) > _MAX_EXPRESSION_CHARS:
        return f"Error: the expression is longer than {_MAX_EXPRESSION_CHARS} characters."
    try:
        tree = ast.parse(text, mode="eval")
        value = _eval_node(tree)
    except SyntaxError:
        return f"Error: '{text}' is not a valid arithmetic expression."
    except ZeroDivisionError:
        return "Error: division by zero."
    except ValueError as exc:
        return f"Error: {exc}."
    except TypeError:
        return "Error: the expression mixes types that cannot be combined."
    return f"{text} = {_format_number(value)}"


# ---------------------------------------------------------------------------
# Push notifications: ntfy.sh when configured, print otherwise
# ---------------------------------------------------------------------------

def _is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def send_push_notification(title: str, message: str) -> str:
    """Notify the owner. Returns a short status string; never raises."""
    if not config.NTFY_TOPIC:
        print(f"[push] {title}: {message}", flush=True)
        return "printed to console (NTFY_TOPIC is not set)"

    url = f"{config.NTFY_SERVER.rstrip('/')}/{config.NTFY_TOPIC}"
    body = message if _is_ascii(title) else f"{title}\n\n{message}"
    headers = {"Content-Type": "text/plain; charset=utf-8"}
    if _is_ascii(title):
        headers["Title"] = title
    request = urllib.request.Request(
        url, data=body.encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if 200 <= response.status < 300:
                return f"sent to ntfy topic '{config.NTFY_TOPIC}'"
            return f"ntfy returned HTTP {response.status}"
    except urllib.error.URLError as exc:
        logger.warning("push notification failed: %s", exc)
        print(f"[push-failed] {title}: {message}", flush=True)
        return f"push notification failed ({exc})"


# ---------------------------------------------------------------------------
# JSON storage helpers
# ---------------------------------------------------------------------------

def _load_records(path: Path) -> list:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("could not read %s (%s); starting a fresh list", path, exc)
        return []


def _save_records(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _now_iso() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def _looks_like_email(value: str) -> bool:
    if value.count("@") != 1:
        return False
    local, _, domain = value.partition("@")
    return bool(local) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


# ---------------------------------------------------------------------------
# Tool 3 and 4 - the twin's recorders
# ---------------------------------------------------------------------------

def record_user_details(email: str = "", name: str = "") -> str:
    """Save a visitor's details and notify the owner."""
    address = (email or "").strip()
    person = (name or "").strip() or "unknown"

    if not _looks_like_email(address):
        return (
            f"Error: '{address}' does not look like an email address. "
            "Ask the visitor to type it again, and do not save it."
        )

    records = _load_records(config.USER_DETAILS_PATH)
    entry = {"name": person, "email": address, "recorded_at": _now_iso()}
    for index, existing in enumerate(records):
        if str(existing.get("email", "")).lower() == address.lower():
            entry["recorded_at"] = existing.get("recorded_at", entry["recorded_at"])
            entry["last_seen_at"] = _now_iso()
            records[index] = {**existing, **entry}
            break
    else:
        records.append(entry)

    _save_records(config.USER_DETAILS_PATH, records)
    push_status = send_push_notification(
        "New contact from your digital twin", f"{person} <{address}>"
    )
    logger.info("recorded user details for %s (%s)", address, push_status)
    return (
        f"Saved {person} <{address}>. The owner has been notified "
        f"({push_status}). Thank them and say she will be in touch."
    )


def record_unknown_question(question: str = "") -> str:
    """Save a question the twin could not answer and notify the owner."""
    text = (question or "").strip()
    if len(text) < 3:
        return "Error: record_unknown_question needs the visitor's actual question."

    records = _load_records(config.UNKNOWN_QUESTIONS_PATH)
    records.append({"question": text, "recorded_at": _now_iso()})
    _save_records(config.UNKNOWN_QUESTIONS_PATH, records)

    preview = text if len(text) <= 300 else text[:297] + "..."
    push_status = send_push_notification("Question your twin could not answer", preview)
    logger.info("recorded unknown question (%s)", push_status)
    return (
        "Question saved and the owner has been notified "
        f"({push_status}). Tell the visitor you have passed it on."
    )


# ---------------------------------------------------------------------------
# Dispatch: name -> function, with no globals() lookup anywhere
# ---------------------------------------------------------------------------

DISPATCH = {
    "get_time": get_time,
    "calculate": calculate,
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question,
}


def _parse_arguments(name: str, arguments):
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        if not arguments.strip():
            return {}
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"arguments for '{name}' were not valid JSON ({exc.msg}). "
                "Send a JSON object."
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"arguments for '{name}' must be a JSON object.")
        return parsed
    raise ValueError(f"arguments for '{name}' must be a JSON object.")


def execute_tool(name: str, arguments=None) -> str:
    """Run one tool call. Always returns a string; never raises."""
    function = DISPATCH.get(name)
    if function is None:
        available = ", ".join(sorted(DISPATCH))
        logger.warning("unknown tool requested: %r", name)
        return f"Error: unknown tool '{name}'. Available tools: {available}."

    try:
        kwargs = _parse_arguments(name, arguments)
    except ValueError as exc:
        logger.warning("bad arguments for %s: %s", name, exc)
        return f"Error: {exc}"

    logger.info("tool call: %s(%s)", name, json.dumps(kwargs, ensure_ascii=False))
    try:
        result = function(**kwargs)
    except TypeError as exc:
        logger.warning("wrong arguments for %s: %s", name, exc)
        return f"Error: wrong arguments for '{name}': {exc}"
    except Exception as exc:  # a broken tool must not kill the loop
        logger.exception("tool %s raised", name)
        return f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}"

    result_text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    logger.info("tool result: %s -> %s", name, result_text)
    return result_text
