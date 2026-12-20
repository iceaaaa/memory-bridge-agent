# One Brain, Two Phones — Memory-Bridge Agent

Built for the **Sentry Agent Tracing Challenge** on DEV: a hand-written
Python agent (no framework) whose v1→v2.1 token cut (16,291 → 2,064 avg
tokens, −87.3%, accuracy 30/30 both) was diagnosed entirely from Sentry
Agent Tracing spans. Copy `.env.example` to `.env` and add your own
`SENTRY_DSN` and `LLM_API_KEY` to run it; the offline tests need neither.

## The story

One person, two phones, two AI accounts — and the two accounts don't share
memory. Phone A thinks Alex lives in Austin, drinks oat milk lattes, and has
a severe peanut allergy. Phone B thinks Alex lives in Seattle, drinks sweet
black coffee, and has *no known food allergies*. (Alex is fictional; all
notes in `data/` are synthetic.)

This agent bridges the two note stores: it searches both accounts, merges
what it finds, and — critically — flags conflicts instead of silently
picking a side.

### v1 vs v2 (the tracing story)

- **v1 (wasteful):** every run stuffs *all 50 notes* into the system prompt,
  search returns up to 10 full-text notes, and conflict checks dump every
  conflict with full note text. It works, but each question drags the whole
  memory along: input tokens and tool-result size explode, and most of that
  context is irrelevant filler (recipes, movie lists, packing lists…).
- **Diagnosis with Sentry Agent Tracing:** `gen_ai.chat` spans show where
  the input tokens go; `gen_ai.execute_tool` spans show which tools return
  bloated results; conversations group each question's runs so v1 and v2
  can be compared side by side (release/environment = `v1` / `v2`).
- **v2 (fixed):** no notes in the prompt. A compact cached memory summary
  rides along, search is top-3 retrieval with clipped results, and conflict
  checks are filtered to the question. Same tools, same questions, same
  answers — a fraction of the tokens.

## Architecture

```
agent.py     hand-written agent loop (no framework) + tools + LLM layer
tracing.py   Sentry manual GenAI instrumentation, DSN-optional
eval.py      10 questions (conflict / merge / recall) x {v1, v2}
data/        synthetic notes: notes_a.json, notes_b.json (25 each)
tests/       offline smoke tests (mock model, no DSN)
results/     metrics.json written by eval.py
```

Tools: `search_notes_a`, `search_notes_b`, `detect_conflicts`,
`summarize_memory`. Conflicts are detected by comparing structured
`fact_key`/`fact_value` pairs across accounts (7 deliberate conflicts:
address, coffee, meeting time, allergy, emergency contact, dog name,
wake time).

### Tracing (`tracing.py`)

Manual instrumentation following Sentry's GenAI span conventions
(sentry-sdk 3.x):

- `gen_ai.invoke_agent` — one span per run, with conversation id
  (`set_conversation_id` when Sentry is enabled)
- `gen_ai.chat` — one span per model call, with
  `gen_ai.request.model`, `gen_ai.provider.name`,
  `gen_ai.usage.input_tokens` / `output_tokens`, finish reasons
- `gen_ai.execute_tool` — one span per tool call, with tool name,
  arguments, and result size
- `release=memory-bridge@v1|v2`, `environment=v1|v2` separate the versions

**No DSN, no problem:** without `SENTRY_DSN` (or without sentry-sdk
installed) spans are local no-ops that still record timing/attributes for
eval metrics. Real Sentry traces are only produced with a real DSN — this
project never fabricates traces or screenshots.

## How to run

Requires Python 3.12+. No dependencies for offline/mock mode.
(`pip install sentry-sdk` only needed to send real traces.)

```bash
cd ~/workspace/memory-bridge-agent

# Smoke tests (offline mock, no key, no DSN)
python3 -m unittest discover -s tests -v

# Single question, both modes
python3 agent.py --mode v1 "What is Alex's home address? Any conflict?"
python3 agent.py --mode v2 "What is Alex's home address? Any conflict?"

# Full eval -> results/metrics.json + comparison table
python3 eval.py            # add --rounds 3 for the final experiment
```

### Environment variables

| Variable | Purpose |
|---|---|
| `LLM_BACKEND` | `siliconflow-surrogate` = SiliconFlow via the Muse Secure Vault connector helper (no key in env). |
| `LLM_API_KEY` | Enables a real model via a raw key. Unset (and no backend) = deterministic offline **mock**. |
| `LLM_BASE_URL` | OpenAI-compatible base URL (default `https://api.openai.com/v1`). Works for OpenRouter/Groq/Gemini-compatible endpoints, local Ollama (`http://localhost:11434/v1`), etc. |
| `LLM_MODEL` | Model name (default `gpt-4o-mini`). |
| `LLM_PROVIDER` | Provider label for tracing (default `openai-compatible`). |
| `SENTRY_DSN` | Enables real Sentry Agent Tracing. Unset = local metrics only. |

## Mock honesty rule

With no `LLM_API_KEY`, a deterministic mock model drives the loop so the
code, tools, tracing, and eval can be smoke-tested offline. Mock token
counts are character-based estimates. Every output, span attribute
(`memory_bridge.usage_source=estimated_mock`), and metrics file labels mock
runs as mock. **Mock numbers must never be presented as real model
results** — the submission's numbers and screenshots come from real-model
runs with a real Sentry DSN.

## Still needed to finalize the entry

1. ~~Sentry account + DSN~~ done 2026-12-16; ~~final 3-round eval~~
   done 2026-12-16 evening (`results/metrics-final.json`, traces in
   Sentry under environments `v1` / `v2`).
2. Screenshots from Sentry Explore → Agents (Conversations / Traces /
   LLM Calls), v1 vs v2.
3. Demo recording and the English DEV submission post.

### SiliconFlow via Muse Secure Vault (verified 2026-12-16)

The user's existing SiliconFlow key is connected through Muse's secure
entry as the custom connector `custom.siliconflow` (host
`api.siliconflow.cn`, bearer placement). The agent calls it through the
connector helper at
`~/workspace/custom-connectors/custom.siliconflow/bin/siliconflow.py`,
which authenticates with a dynamic credential surrogate — the real key
never enters this repo, the environment, command arguments, or logs.

Verified on 2026-12-16: `GET /v1/models` succeeded and lists
`Qwen/Qwen3-8B`; a tiny chat completion with `enable_thinking=false`
returned normally (no identity-verification block); tool calling works.

```bash
cd ~/workspace/memory-bridge-agent
LLM_BACKEND=siliconflow-surrogate LLM_MODEL=Qwen/Qwen3-8B \
  python3 agent.py --mode v2 "What is Alex's home address? Any conflict?"
LLM_BACKEND=siliconflow-surrogate LLM_MODEL=Qwen/Qwen3-8B \
  python3 eval.py --rounds 1 --out metrics.json
```

For SiliconFlow Qwen3, `agent.py` sends `enable_thinking=false` by default
(override with `LLM_ENABLE_THINKING=true`) so the v1/v2 comparison measures
context hygiene rather than reasoning verbosity, and caps output via
`LLM_MAX_TOKENS` (default 1024). The connector helper retries 429/5xx up
to 4 times with backoff. Do not switch to a paid model without the user's
approval.

### Final real-model results (3 rounds, 2026-12-16 evening)

`Qwen/Qwen3-8B` via SiliconFlow, temperature 0, `enable_thinking=false`,
10 questions × 3 rounds = 30 runs per mode, token counts reported by
SiliconFlow, Sentry tracing enabled for both modes (environment/release
`v1` / `v2`). Full data in `results/metrics-final.json`. Sentry flush
succeeded; 342 spans sent (204 v1 + 138 v2), zero retries/errors.

| metric | v1 (wasteful) | v2 (fixed) |
|---|---|---|
| accuracy | 30/30 | 27/30 |
| avg input tokens | 16,073.7 | 1,819.9 |
| avg output tokens | 217.7 | 97.0 |
| avg total tokens | 16,291.4 | 1,916.9 |
| avg latency | 23,033 ms | 6,346 ms |
| avg tool calls | 2.8 | 1.6 |
| avg LLM calls | 3.0 | 2.0 |
| avg tool-result chars | 9,908 | 888 |

v2 total-token reduction vs v1: **88.2%**; latency down ~72%.
The only v2 miss, in all 3 rounds (temperature 0 makes rounds near
identical), is q09 morning-routine: v2 still answers largely from the
cached summary with a single tool call and omits the run/journal
details. That accuracy/token trade-off is part of the honest story.
Note: the SDK reports one shared trace id for the whole eval process;
use conversation ids (recorded per run in `metrics-final.json`) and the
`v1`/`v2` environment filter to find individual runs in Sentry.


### v2.1: fixing the q09 miss (3-round v2 re-run, 2026-12-16 evening)

The q09 debugging story, honestly: the prompt guardrail added after the
preliminary run ("the summary is only an index; search both accounts")
was **not enough**. In the formal run v2 still answered the
morning-routine question after a single `summarize_memory` call,
regurgitating the cached summary — which only holds structured
`fact_value`s (wake time), while the run/journal details live in note
text. Sentry traces made this visible: 1 tool call, no searches.

v2.1 fixes it structurally, not by prompt pleading:

1. **Tool scoping:** v2 no longer offers `summarize_memory` (the cached
   summary already rides in the prompt, so the tool only invites the
   shortcut). Broad merge questions (summarize / routine / overview)
   get search tools only.
2. **Retrieval-coverage guardrail:** for broad merge questions the
   agent loop refuses a final answer until both `search_notes_a` and
   `search_notes_b` have been called, nudging the model to search the
   missing account(s) first (max 2 nudges; counted on the root span as
   `memory_bridge.coverage_nudges`).
3. Prompt now asks for exactly the two searches, in parallel, then
   the answer.

Single-question real test first: q09 correct (run + journal), 2 tool
calls, 2,067 total tokens. (An intermediate prompt-only fix also
passed q09 but cost 5,537 tokens over 5 tool calls — tool scoping is
what made it cheap.) Then v2 only, 3 rounds, Sentry tracing on
(environment `v2`, release `memory-bridge@v2.1`), full data in
`results/metrics-final-v2fix.json`; flush succeeded, 150 spans sent,
zero retries/errors. `results/metrics-final.json` is unchanged.

Combined final comparison (v1 from the formal run + v2.1 re-run):

| metric | v1 (wasteful) | v2 (first fix) | v2.1 (coverage guardrail) |
|---|---|---|---|
| accuracy | 30/30 | 27/30 | **30/30** |
| avg input tokens | 16,073.7 | 1,819.9 | 1,911.5 |
| avg output tokens | 217.7 | 97.0 | 152.8 |
| avg total tokens | 16,291.4 | 1,916.9 | **2,064.3** |
| avg latency | 23,033 ms | 6,346 ms | 7,889 ms |
| avg tool calls | 2.8 | 1.6 | 2.0 |
| avg LLM calls | 3.0 | 2.0 | 2.0 |
| avg tool-result chars | 9,908 | 888 | 1,076 |

v2.1 total-token reduction vs v1: **87.3%**, latency down ~66%, with
accuracy back to parity (30/30). The guardrail costs ~150 extra
tokens/run vs v2 — the price of actually retrieving from both
accounts on every question. Example conversation ids (find runs in
Sentry by conversation id + environment `v2` / release
`memory-bridge@v2.1`): q09 `memory-bridge-v2-a52bcefc`,
`memory-bridge-v2-f21222f6`, `memory-bridge-v2-7cd731a0` (2,077
tokens each); q01 `memory-bridge-v2-05cca92f`.

### Preliminary real-model results (1 round, 2026-12-16) — superseded

`Qwen/Qwen3-8B`, temperature 0, `enable_thinking=false`, 10 questions per
mode, token counts reported by SiliconFlow. Full data in
`results/metrics.json`; the earlier offline mock run is preserved in
`results/metrics-mock.json`. These are preliminary 1-round numbers, not
the final experiment.

| metric | v1 (wasteful) | v2 (fixed) |
|---|---|---|
| accuracy | 9/10 | 9/10 |
| avg input tokens | 16,073.7 | 1,509.6 |
| avg output tokens | 225.0 | 93.4 |
| avg total tokens | 16,298.7 | 1,603.0 |
| avg latency | 13,698 ms | 5,682 ms |
| avg tool calls | 2.8 | 1.0 |
| avg tool-result chars | 9,908 | 557 |

v2 total-token reduction vs v1: **90.2%**, with zero retries or errors.
The two misses are instructive: v1's coffee answer was substantively
correct but said "disagree" instead of the expected substring "conflict";
v2's morning-routine answer leaned on the compact summary, skipped
retrieving the routine details, and missed the run/journal facts — a real
v2 weakness to address before the final 3-round run.

### Fixes after the preliminary run (2026-12-16 evening)

- v2 system prompt now states the cached summary is only an index, not a
  complete source, and requires searching both accounts for note-level
  details before answering (routines / "summarize" questions especially).
- Eval scoring accepts "disagree" as well as "conflict" for flagging a
  conflict, so wording alone no longer costs a point.
- Offline tests: 5/5 pass (added a regression test for the v2 guardrail).
- Not yet re-verified with the real model; do that (single v2
  morning-routine question first) before the final 3-round run with the
  Sentry DSN. Preliminary numbers above are unchanged.

### Sentry live trace verified (2026-12-16 evening)

- `sentry-sdk==3.1.0` installed in the project `.venv` (pinned in
  `requirements.txt`). The DSN lives only in the gitignored, chmod-600
  `.env`; `tracing.py` loads it when `SENTRY_DSN` is unset, and an
  explicitly empty `SENTRY_DSN` disables Sentry (tests stay offline).
- SDK 3.x notes: `start_span(name, attributes)` with the op as the
  `sentry.op` attribute; conversation id via
  `get_current_scope().set_conversation_id(...)`;
  `data_collection={"user_info": False}` replaces `send_default_pii`.
- First real trace: one v2 address-conflict question on Qwen/Qwen3-8B
  produced 1 `gen_ai.invoke_agent` + 2 `gen_ai.chat` + 2
  `gen_ai.execute_tool` spans (release `memory-bridge@v2`, environment
  `v2`), envelope POST returned HTTP 200, answer correctly flagged the
  Austin/Seattle conflict (2,035 in / 88 out tokens, ~6.0 s).
