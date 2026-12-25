---
title: Digital Twin Agent
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: A hand-built agent loop that answers as its owner
---

# Week 7 — Agent Foundations: a digital twin, built without a framework

The model never executes anything. It asks for a tool, this code decides whether
the tool exists, runs it, and hands the result back. That loop is written by hand
in `agent.py` — no LangChain, no smolagents, no decorators.

The public result is a Gradio chat app where visitors talk to a digital twin of
**Shimaa Reda**, an instructor in the Faculty of Engineering at Cairo University.

## The four parts of the brief

| Part | What it asks for | Where it lives |
| --- | --- | --- |
| 1 | Hand-written JSON schemas, a `DISPATCH` dict, an AST calculator | `tools.py` |
| 2 | `run_agent()` as a while-loop, max-iteration guard, error feedback, logging | `agent.py` |
| 3 | Digital twin with `record_user_details` and `record_unknown_question` | `agent.py` + `tools.py` |
| 4 | `gr.ChatInterface`, Hugging Face Spaces, keys in Secrets | `app.py` + this file |

## Files

```
config.py                 every setting, read from environment variables
llm.py                    the model client (Hugging Face by default, OpenAI-compatible as a fallback)
tools.py                  schemas, get_time, calculate, the two recorders, DISPATCH, execute_tool
agent.py                  the loop: run_agent(user_message)
app.py                    the Gradio UI - also the Space's entry point
about_me.md               the twin's context: who Shimaa is
build_walkthrough.ipynb   the same build, step by step, in a notebook
test_offline.py           20 checks that run without any API key
requirements.txt          dependencies
data/                     where the twin writes what it records (git-ignored)
```

## How the loop works

```
run_agent("what time is it in Cairo?")
  -> model returns tool_calls: [get_time({"timezone": "Africa/Cairo"})]
  -> we append the assistant message, then run the tool
  -> we append a "tool" message with the result
  -> we call the model again
  -> model returns plain text, no tool_calls: that is the answer
```

Three details that are easy to get wrong and are handled here:

1. **The assistant message goes in before the tool results.** A tool result with
   no preceding `tool_calls` message is a transcript the model cannot read.
2. **Every tool call in one response is run**, not just the first one.
3. **A failing tool is a message, not an exception.** `execute_tool` always
   returns a string, so the model can read the error and try something else.

The guard stops after `MAX_ITERATIONS` (default 8) model calls and returns a
plain explanation instead of looping forever.

## Run it locally

You need Python 3.10 or newer. In a terminal, from this folder:

```bash
# 1. a virtual environment (once)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. the dependencies (once)
pip install -r requirements.txt

# 3. a token, so the model can answer
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx     # Windows PowerShell: $env:HF_TOKEN="hf_..."

# 4. start the app
python app.py
```

Open the address it prints (usually `http://127.0.0.1:7860`). Without a token the
app still starts and the chat answers with a message telling you what is missing.

### Choosing the model

The client lives in `llm.py`, so switching providers means editing one file's
worth of environment variables, not the app.

| What you want | Set |
| --- | --- |
| Hugging Face Inference (default) | `HF_TOKEN`, optionally `HF_MODEL_ID` |
| OpenAI | `OPENAI_API_KEY`, optionally `OPENAI_MODEL` |
| Any OpenAI-compatible server (Groq, Together, Ollama, vLLM) | `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` |
| Force one backend | `MODEL_BACKEND=hf` or `MODEL_BACKEND=openai` |

If `OPENAI_API_KEY` is set it wins; otherwise the Hugging Face client is used.

For a fully local model with Ollama:

```bash
export OPENAI_API_KEY=ollama
export OPENAI_BASE_URL=http://localhost:11434/v1
export OPENAI_MODEL=llama3.1
python app.py
```

### Push notifications

`record_user_details` and `record_unknown_question` each save a JSON record and
send a notification.

- With `NTFY_TOPIC` set, the notification is POSTed to
  `https://ntfy.sh/<topic>` (`NTFY_SERVER` changes the host).
- Without it, the notification is printed in the console.

Try it: install the free ntfy app, subscribe to a topic name you invent, then
`export NTFY_TOPIC=my-secret-topic-name`. Any visitor who leaves an email
address will now buzz your phone.

### All environment variables

| Variable | Default | What it does |
| --- | --- | --- |
| `HF_TOKEN` | – | Hugging Face token for `InferenceClient` |
| `HF_MODEL_ID` | `Qwen/Qwen2.5-7B-Instruct` | model used through Hugging Face |
| `OPENAI_API_KEY` | – | switches to an OpenAI-compatible client |
| `OPENAI_BASE_URL` | – | custom endpoint for the OpenAI-compatible client |
| `OPENAI_MODEL` | `gpt-4o-mini` | model name for that client |
| `MODEL_BACKEND` | auto | `hf` or `openai` |
| `MAX_TOKENS` | `1024` | per model call |
| `TEMPERATURE` | `0.3` | per model call |
| `MAX_ITERATIONS` | `8` | the loop guard |
| `NTFY_TOPIC` | – | push notifications on; printed if empty |
| `NTFY_SERVER` | `https://ntfy.sh` | ntfy host |
| `DATA_DIR` | `./data` | where the JSON records are written |
| `LOG_LEVEL` | `INFO` | set `DEBUG` to see every message |

## Tests

```bash
python test_offline.py
```

20 checks, no API key and no network needed: the schemas, `get_time`, what the
calculator allows and refuses (`__import__`, `open()`, strings, `9**9**9`),
unknown tool names, malformed JSON arguments, a single tool call, two tool calls
in one response, assistant-before-tool ordering, the iteration guard, a tool that
raises, JSON persistence, and that `app.py` imports and serves.

## Deploy to Hugging Face Spaces (beginner steps)

A Space is a free public host for Gradio apps. It reads `app.py` and installs
`requirements.txt`. About five minutes.

1. **Account.** Sign in at <https://huggingface.co> (free).
2. **Token.** Go to <https://huggingface.co/settings/tokens> → *Create new token*
   → type **Read** (a Write token is only needed if you later push by command
   line). Copy it; it looks like `hf_...`.
3. **Create the Space.** <https://huggingface.co/new-space> → give it a name →
   **SDK: Gradio** → **Hardware: CPU basic (free)** → *Create Space*.
4. **Upload the files.** On the Space page open the **Files** tab → *Add file* →
   *Upload files*. Drag in everything in this folder **except** `data/` and
   `.venv/`. The YAML block at the top of this README is what tells Spaces how to
   run the app; keep it at the very top of the file.
   *(By command line, if you prefer: `git clone` the Space, copy these files in,
   then `git add . && git commit -m "Week 7 twin" && git push`.)*
5. **Add the secret.** Space page → **Settings** → *Variables and secrets* →
   *New secret* → name `HF_TOKEN`, paste the token from step 2 → *Save*.
   Optionally add `NTFY_TOPIC` the same way (as a secret, or as a variable).
   **Never** put a token in `config.py`, `app.py` or any committed file.
6. **Restart.** **Settings** → *Restart this Space*. Watch the **Logs** tab: it
   builds, installs, then prints `Running on local URL`.
7. **Open it.** Your public URL is
   `https://huggingface.co/spaces/<your-username>/<space-name>`. That is the link
   to submit.

If the build fails, the **Logs** tab names the file and line. The usual causes
are a missing secret (`HF_TOKEN`) and a typo in `requirements.txt`.

## Push to GitHub

```bash
git init
git add .
git commit -m "Week 7: hand-built agent loop and digital twin"
git branch -M main
git remote add origin https://github.com/<your-username>/week7-digital-twin.git
git push -u origin main
```

`.gitignore` already keeps `.env`, `data/` and `__pycache__/` out of the repo, so
no token and no visitor email address can be committed by accident.

## About the records

Visitor emails and unanswered questions are appended to JSON files in `data/`.
On a Space, that folder is wiped when the Space restarts unless you enable
persistent storage, so treat these as a demo of the mechanism. For real use,
point `DATA_DIR` at a mounted volume, or send the records to a database or a
webhook instead of a file — the two functions in `tools.py` are the only place
that would change.

## Known limits

- Tool arguments are not schema-validated beyond the function's own checks; a
  wrong-typed argument comes back as a readable error rather than a rejection
  before the call.
- There is no rate limiting on the public Space, so a busy link can burn through
  inference credits.
- The twin answers only from `about_me.md`. Placeholders there (office hours,
  personal links) are left for Shimaa to fill in.
