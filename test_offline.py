"""Offline tests: everything that can be checked without a live model key.

    python test_offline.py          # plain asserts, no pytest needed
    python -m pytest test_offline.py -q   # also works if pytest is installed

Covers: the hand-written schemas, get_time, the AST calculator and what it
refuses, DISPATCH behaviour for unknown tools and bad arguments, the loop
(single call, several calls in one response, message ordering, iteration guard,
tool errors fed back), JSON persistence, and that app.py imports cleanly.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Point storage at a scratch directory before anything reads config.
_TMP = Path(tempfile.mkdtemp(prefix="twin-tests-"))
os.environ["DATA_DIR"] = str(_TMP)
os.environ["NTFY_TOPIC"] = ""  # force the print path, never hit the network

import config  # noqa: E402
import tools  # noqa: E402
import agent  # noqa: E402
import llm  # noqa: E402

config.DATA_DIR = _TMP
config.USER_DETAILS_PATH = _TMP / "user_details.json"
config.UNKNOWN_QUESTIONS_PATH = _TMP / "unknown_questions.json"


class ScriptedClient:
    """A stand-in for the model: replays a fixed list of responses."""

    name = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append([dict(m) for m in messages])
        if self.responses:
            return self.responses.pop(0)
        return {"content": "done", "tool_calls": []}


def tool_call(name, arguments, call_id="call_1"):
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments)}


# --- Part 1 -----------------------------------------------------------------

def test_schemas_are_hand_written_and_valid():
    for schema in tools.ALL_TOOL_SCHEMAS:
        assert schema["type"] == "function", schema
        function = schema["function"]
        assert function["name"] and function["description"]
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert parameters["required"], schema
        for required in parameters["required"]:
            assert required in parameters["properties"], schema
    names = [s["function"]["name"] for s in tools.ALL_TOOL_SCHEMAS]
    assert names == ["get_time", "calculate", "record_user_details", "record_unknown_question"]
    assert [s["function"]["name"] for s in tools.PART1_TOOL_SCHEMAS] == ["get_time", "calculate"]


def test_get_time():
    assert "Africa/Cairo" in tools.get_time("Africa/Cairo")
    assert tools.get_time("Africa/Cairo")[:2] == "20"
    assert tools.get_time("Nowhere/Land").startswith("Error:")
    assert tools.get_time("").startswith("Error:")


def test_calculate_allows():
    assert tools.calculate("2+3*4") == "2+3*4 = 14"
    assert tools.calculate("(2+3)*4").endswith("= 20")
    assert tools.calculate("2**10").endswith("= 1024")
    assert tools.calculate("7/2").endswith("= 3.5")
    assert tools.calculate("10 % 3").endswith("= 1")
    assert tools.calculate("-5+2").endswith("= -3")


def test_calculate_refuses():
    for bad in [
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "[1,2,3]",
        "'a'*3",
        "x + 1",
        "1+",
        "9**9**9",
        "1/0",
        "",
    ]:
        result = tools.calculate(bad)
        assert result.startswith("Error:"), (bad, result)


def test_dispatch_never_uses_globals():
    assert set(tools.DISPATCH) == {
        "get_time",
        "calculate",
        "record_user_details",
        "record_unknown_question",
    }
    result = tools.execute_tool("system", {"command": "ls"})
    assert result.startswith("Error: unknown tool")
    assert "Available tools" in result


def test_execute_tool_error_paths():
    assert tools.execute_tool("calculate", "not json").startswith("Error:")
    assert tools.execute_tool("get_time", {"nope": 1}).startswith("Error: wrong arguments")
    assert tools.execute_tool("calculate", {"expression": "1/0"}).startswith("Error:")
    assert tools.execute_tool("get_time", {"timezone": "UTC"}).startswith("20")


# --- Part 2 -----------------------------------------------------------------

def test_loop_single_tool_call_and_message_order():
    client = ScriptedClient(
        [
            {"content": "", "tool_calls": [tool_call("get_time", {"timezone": "UTC"})]},
            {"content": "It is a fine time in UTC.", "tool_calls": []},
        ]
    )
    answer = agent.run_agent("what time is it?", client=client)

    assert answer == "It is a fine time in UTC."
    assert len(client.calls) == 2

    second_call = client.calls[1]
    roles = [m["role"] for m in second_call]
    assert roles[0] == "system" and roles[1] == "user"
    assistant_index = roles.index("assistant")
    tool_index = roles.index("tool")
    assert assistant_index < tool_index, "assistant tool_calls must precede tool results"
    assert second_call[assistant_index]["tool_calls"][0]["function"]["name"] == "get_time"
    assert second_call[tool_index]["tool_call_id"] == "call_1"
    assert "UTC" in second_call[tool_index]["content"]


def test_loop_handles_two_calls_in_one_response():
    client = ScriptedClient(
        [
            {
                "content": "",
                "tool_calls": [
                    tool_call("get_time", {"timezone": "Africa/Cairo"}, "call_a"),
                    tool_call("calculate", {"expression": "45*8"}, "call_b"),
                ],
            },
            {"content": "Both done.", "tool_calls": []},
        ]
    )
    trace = []
    answer = agent.run_agent("two things please", client=client, trace=trace)

    assert answer == "Both done."
    assert [step["tool"] for step in trace] == ["get_time", "calculate"]
    tool_messages = [m for m in client.calls[1] if m["role"] == "tool"]
    assert len(tool_messages) == 2
    assert {m["tool_call_id"] for m in tool_messages} == {"call_a", "call_b"}


def test_loop_iteration_guard_stops_cleanly():
    looping = {"content": "", "tool_calls": [tool_call("get_time", {"timezone": "UTC"})]}
    client = ScriptedClient([looping] * 20)
    answer = agent.run_agent("loop forever", client=client, max_iterations=3)

    assert len(client.calls) == 3, "the guard must stop after max_iterations calls"
    assert "limit of 3 tool steps" in answer


def test_loop_feeds_tool_errors_back_to_the_model():
    client = ScriptedClient(
        [
            {"content": "", "tool_calls": [tool_call("launch_rocket", {"target": "moon"})]},
            {"content": "Sorry, I cannot do that.", "tool_calls": []},
        ]
    )
    answer = agent.run_agent("launch a rocket", client=client)

    assert answer == "Sorry, I cannot do that."
    tool_message = [m for m in client.calls[1] if m["role"] == "tool"][0]
    assert tool_message["content"].startswith("Error: unknown tool")


def test_loop_survives_a_crashing_tool(monkeypatch=None):
    original = tools.DISPATCH["get_time"]

    def explode(**kwargs):
        raise RuntimeError("boom")

    tools.DISPATCH["get_time"] = explode
    try:
        client = ScriptedClient(
            [
                {"content": "", "tool_calls": [tool_call("get_time", {"timezone": "UTC"})]},
                {"content": "Recovered.", "tool_calls": []},
            ]
        )
        answer = agent.run_agent("break it", client=client)
        assert answer == "Recovered."
        tool_message = [m for m in client.calls[1] if m["role"] == "tool"][0]
        assert "failed" in tool_message["content"] and "boom" in tool_message["content"]
    finally:
        tools.DISPATCH["get_time"] = original


def test_system_prompt_uses_about_me():
    prompt = agent.build_system_prompt("Shimaa teaches BSC111 Physics at Cairo University.")
    assert "digital twin" in prompt.lower()
    assert "BSC111 Physics" in prompt
    assert "record_unknown_question" in prompt


def test_history_is_cleaned_and_capped():
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "tool", "content": "should be dropped"},
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": None},
    ]
    cleaned = agent._clean_history(history)
    assert cleaned == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
    ]


# --- Part 3 -----------------------------------------------------------------

def test_record_user_details_persists():
    result = tools.record_user_details("visitor@example.com", "Nour")
    assert result.startswith("Saved Nour <visitor@example.com>")
    records = json.loads(config.USER_DETAILS_PATH.read_text())
    assert records[0]["email"] == "visitor@example.com"
    assert records[0]["name"] == "Nour"
    assert records[0]["recorded_at"]

    tools.record_user_details("visitor@example.com", "Nour Again")
    records = json.loads(config.USER_DETAILS_PATH.read_text())
    assert len(records) == 1, "the same email should update, not duplicate"
    assert records[0]["name"] == "Nour Again"


def test_record_user_details_rejects_bad_email():
    assert tools.record_user_details("not-an-email", "X").startswith("Error:")
    assert tools.record_user_details("", "").startswith("Error:")


def test_record_unknown_question_persists():
    result = tools.record_unknown_question("What is the airspeed of a swallow?")
    assert result.startswith("Question saved")
    records = json.loads(config.UNKNOWN_QUESTIONS_PATH.read_text())
    assert records[-1]["question"] == "What is the airspeed of a swallow?"
    assert tools.record_unknown_question("  ").startswith("Error:")


def test_push_falls_back_to_print(capsys=None):
    assert "NTFY_TOPIC is not set" in tools.send_push_notification("t", "m")


# --- Part 4 -----------------------------------------------------------------

def test_app_imports_cleanly():
    try:
        import gradio  # noqa: F401
    except ImportError:
        print("    (skipped: gradio is not installed in this environment)")
        return
    import app

    assert app.demo is not None
    assert callable(app.respond)
    assert app.respond("", []) != ""


def test_client_normalisation_without_a_key():
    """The SDK is stubbed, so this checks our normalisation, not the network."""

    class _Function:
        def __init__(self, name, arguments):
            self.name, self.arguments = name, arguments

    class _Call:
        def __init__(self, cid, name, arguments):
            self.id, self.function = cid, _Function(name, arguments)

    class _Message:
        def __init__(self):
            self.content = "  hello  "
            self.tool_calls = [_Call("call_9", "calculate", '{"expression": "1+1"}')]

    class _Choice:
        message = _Message()

    class _Response:
        choices = [_Choice()]

    class _Stub:
        def chat_completion(self, **kwargs):
            return _Response()

    hf = object.__new__(llm.HFChatClient)
    hf.model_id, hf._client = "stub/model", _Stub()
    result = hf.chat([{"role": "user", "content": "hi"}], tools=tools.ALL_TOOL_SCHEMAS)
    assert result["tool_calls"] == [
        {"id": "call_9", "name": "calculate", "arguments": '{"expression": "1+1"}'}
    ]
    assert llm.assistant_message(result)["tool_calls"][0]["type"] == "function"

    class _Broken:
        def chat_completion(self, **kwargs):
            raise ConnectionError("no route to host")

    broken = object.__new__(llm.HFChatClient)
    broken.model_id, broken._client = "stub/model", _Broken()
    try:
        broken.chat([{"role": "user", "content": "hi"}])
    except llm.ModelError as exc:
        assert "no route to host" in str(exc)
    else:
        raise AssertionError("a failing model call must raise ModelError")


def test_unconfigured_client_explains_itself():
    try:
        llm.UnconfiguredClient().chat([{"role": "user", "content": "hi"}])
    except llm.ModelError as exc:
        assert "HF_TOKEN" in str(exc) and "OPENAI_API_KEY" in str(exc)
    else:
        raise AssertionError("the unconfigured client must raise ModelError")


def main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items()) if name.startswith("test_")]
    failures = 0
    for name, test in tests:
        try:
            test()
            print(f"PASS  {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
