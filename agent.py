"""One Brain, Two Phones — a memory-bridge agent.

Merges notes from two phone accounts (data/notes_a.json, data/notes_b.json),
answers questions, and flags conflicts between the two accounts.

Two modes, same tools, same questions — the difference is context hygiene:
  v1 (wasteful):  ALL notes are stuffed into the system prompt every run,
                  search returns up to 10 full-text notes, conflict checks
                  dump every conflict in full.
  v2 (fixed):     no notes in the prompt; top-3 retrieval with clipped
                  results, conflict checks filtered to the question, and a
                  compact cached memory summary.

LLM layer is model-agnostic:
  - If LLM_BACKEND=siliconflow-surrogate, calls SiliconFlow through the
    Muse custom-connector helper, which authenticates with a dynamic
    credential surrogate. The real key never enters this process, its
    environment, or any file.
  - Else if LLM_API_KEY is set, uses any OpenAI-compatible
    chat-completions API (LLM_BASE_URL, LLM_MODEL env vars).
  - Otherwise uses a deterministic offline MOCK model for smoke tests.
    Mock runs are labeled "mock" in every output and metric; their token
    numbers are character-based estimates, NOT real model results.

Usage:
  python3 agent.py --mode v1 "What is Alex's home address?"
  python3 agent.py --mode v2 "Any conflicts about allergies?"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import tracing

BASE_DIR = Path(__file__).resolve().parent
AGENT_NAME = "memory-bridge"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "how", "does", "do", "did", "any", "about", "of",
    "to", "in", "on", "for", "and", "or", "alex", "alexs", "s", "me",
    "tell", "please", "there", "it", "its", "his", "her", "their",
}


# --------------------------------------------------------------------------
# Data + tools
# --------------------------------------------------------------------------

def load_notes() -> dict[str, list[dict[str, Any]]]:
    notes = {}
    for key, fname in (("a", "notes_a.json"), ("b", "notes_b.json")):
        with open(BASE_DIR / "data" / fname, encoding="utf-8") as fh:
            notes[key] = json.load(fh)["notes"]
    return notes


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def _score(query_tokens: set[str], note: dict[str, Any]) -> int:
    haystack = " ".join(
        [note.get("title", ""), " ".join(note.get("tags", [])),
         note.get("fact_key", "").replace("_", " "), note.get("text", "")]
    )
    note_tokens = _tokens(haystack)
    score = len(query_tokens & note_tokens)
    # Tag / fact-key hits are strong signals.
    score += 3 * len(query_tokens & set(note.get("tags", [])))
    if note.get("fact_key"):
        score += 3 * len(query_tokens & _tokens(note["fact_key"].replace("_", " ")))
    return score


def _format_note(note: dict[str, Any], account: str, clip: Optional[int]) -> str:
    fact = ""
    if note.get("fact_key"):
        fact = f" [{note['fact_key']} = {note['fact_value']}]"
    text = note["text"]
    if clip is not None and len(text) > clip:
        text = text[:clip].rstrip() + "…"
    return f"({account} {note['id']} {note['date']}) {note['title']}{fact}: {text}"


class Tools:
    """The four agent tools. Behavior differs by mode (that is the point)."""

    def __init__(self, notes: dict[str, list[dict[str, Any]]], mode: str):
        self.notes = notes
        self.mode = mode
        self._summary_cache: dict[str, str] = {}

    # -- search ---------------------------------------------------------
    def _search(self, account: str, query: str) -> str:
        q = _tokens(query)
        ranked = sorted(
            self.notes[account],
            key=lambda n: (_score(q, n), n["date"]),
            reverse=True,
        )
        if self.mode == "v1":
            chosen = [n for n in ranked if _score(q, n) > 0][:10] or ranked[:10]
            clip = None  # full text, every time
        else:
            chosen = [n for n in ranked if _score(q, n) > 0][:3]
            clip = 280
        if not chosen:
            return f"No matching notes in account {account.upper()}."
        return "\n".join(_format_note(n, account.upper(), clip) for n in chosen)

    def search_notes_a(self, query: str) -> str:
        return self._search("a", query)

    def search_notes_b(self, query: str) -> str:
        return self._search("b", query)

    # -- conflicts --------------------------------------------------------
    def all_conflicts(self) -> list[dict[str, Any]]:
        by_key: dict[str, dict[str, dict[str, Any]]] = {}
        for account in ("a", "b"):
            for note in self.notes[account]:
                if note.get("fact_key"):
                    by_key.setdefault(note["fact_key"], {})[account] = note
        conflicts = []
        for key, pair in sorted(by_key.items()):
            if "a" in pair and "b" in pair:
                if pair["a"]["fact_value"].strip().lower() != pair["b"]["fact_value"].strip().lower():
                    conflicts.append({"fact_key": key, "a": pair["a"], "b": pair["b"]})
        return conflicts

    def detect_conflicts(self, query: str = "") -> str:
        conflicts = self.all_conflicts()
        if self.mode == "v2" and query:
            q = _tokens(query)
            relevant = [
                c for c in conflicts
                if q & _tokens(c["fact_key"].replace("_", " "))
                or q & set(c["a"].get("tags", [])) | q & set(c["b"].get("tags", []))
            ]
            conflicts = relevant or conflicts[:1]
        if not conflicts:
            return "No conflicts found between account A and account B."
        lines = []
        for c in conflicts:
            lines.append(
                f"CONFLICT {c['fact_key']}: "
                f"A ({c['a']['date']}) = {c['a']['fact_value']} | "
                f"B ({c['b']['date']}) = {c['b']['fact_value']}"
            )
            if self.mode == "v1":
                lines.append(f"  A full note: {c['a']['text']}")
                lines.append(f"  B full note: {c['b']['text']}")
        return "\n".join(lines)

    # -- summary ----------------------------------------------------------
    def summarize_memory(self) -> str:
        digest = hashlib.sha256(
            json.dumps(self.notes, sort_keys=True).encode()
        ).hexdigest()[:12]
        if self.mode == "v2" and digest in self._summary_cache:
            return self._summary_cache[digest] + "\n(summary served from cache)"
        facts: dict[str, dict[str, str]] = {}
        for account in ("a", "b"):
            for note in self.notes[account]:
                if note.get("fact_key"):
                    facts.setdefault(note["fact_key"], {})[account] = note["fact_value"]
        if self.mode == "v1":
            # Rebuild a verbose dump every call; no cache.
            parts = ["Merged memory (verbose):"]
            for key in sorted(facts):
                parts.append(f"- {key}: {facts[key]}")
            for account in ("a", "b"):
                for note in self.notes[account]:
                    parts.append(_format_note(note, account.upper(), None))
            return "\n".join(parts)
        parts = ["Merged memory summary:"]
        conflict_keys = {c["fact_key"] for c in self.all_conflicts()}
        for key in sorted(facts):
            vals = facts[key]
            if key in conflict_keys:
                parts.append(f"- {key}: CONFLICT A={vals.get('a')} vs B={vals.get('b')}")
            else:
                parts.append(f"- {key}: {vals.get('a') or vals.get('b')}")
        summary = "\n".join(parts)
        self._summary_cache[digest] = summary
        return summary

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "search_notes_a":
            return self.search_notes_a(str(arguments.get("query", "")))
        if name == "search_notes_b":
            return self.search_notes_b(str(arguments.get("query", "")))
        if name == "detect_conflicts":
            return self.detect_conflicts(str(arguments.get("query", "")))
        if name == "summarize_memory":
            return self.summarize_memory()
        return f"Unknown tool: {name}"


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_notes_a",
            "description": "Search notes from phone account A.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes_b",
            "description": "Search notes from phone account B.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_conflicts",
            "description": "Compare structured facts between accounts A and B and report conflicts.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_memory",
            "description": "Return a merged summary of known facts from both accounts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def tool_schemas_for(mode: str, broad_question: bool = False) -> list[dict[str, Any]]:
    """Scope the tool list by mode/question type (v2.1).

    v2 already carries the cached summary in its prompt, so offering
    summarize_memory only invites the summary-only shortcut that caused
    the q09 miss. Broad merge questions get search tools only, so the
    model cannot spend calls on conflict/summary tools instead of
    retrieving note-level details from both accounts.
    """
    if mode != "v2":
        return TOOL_SCHEMAS
    names = {"search_notes_a", "search_notes_b"} if broad_question else {
        "search_notes_a", "search_notes_b", "detect_conflicts"}
    return [t for t in TOOL_SCHEMAS if t["function"]["name"] in names]


# --------------------------------------------------------------------------
# LLM layer
# --------------------------------------------------------------------------

@dataclass
class LLMResponse:
    content: Optional[str]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    finish_reason: str = "stop"
    usage_source: str = "reported"
    retries: int = 0


def _estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat-completions client (stdlib only)."""

    def __init__(self) -> None:
        self.base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ["LLM_API_KEY"]
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.provider = os.environ.get("LLM_PROVIDER", "openai-compatible")
        self.is_mock = False

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": getattr(self, "tools", TOOL_SCHEMAS),
            "temperature": 0,
            "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "1024")),
        }
        # SiliconFlow Qwen3 models default to thinking mode, which adds
        # latency/output tokens and can muddy tool calling. Disable it for
        # this agent unless explicitly overridden; the v1/v2 comparison
        # should measure context hygiene, not reasoning verbosity.
        if "siliconflow" in self.base_url and self.model.startswith("Qwen/Qwen3"):
            payload["enable_thinking"] = os.environ.get(
                "LLM_ENABLE_THINKING", "false"
            ).lower() in ("1", "true", "yes")
        extra = os.environ.get("LLM_EXTRA_BODY")
        if extra:
            payload.update(json.loads(extra))
        data = None
        for attempt in range(3):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as resp:
                    data = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
                time.sleep(2 ** attempt * 2)
        assert data is not None
        choice = data["choices"][0]
        message = choice["message"]
        tool_calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"id": call.get("id", uuid.uuid4().hex),
                               "name": fn.get("name", ""), "arguments": args})
        usage = data.get("usage") or {}
        return LLMResponse(
            content=message.get("content"),
            tool_calls=tool_calls,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason") or "stop",
            usage_source="reported" if usage else "estimated",
        )


def _parse_chat_response(data: dict[str, Any], retries: int = 0) -> LLMResponse:
    choice = data["choices"][0]
    message = choice["message"]
    tool_calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append({"id": call.get("id", uuid.uuid4().hex),
                           "name": fn.get("name", ""), "arguments": args})
    usage = data.get("usage") or {}
    return LLMResponse(
        content=message.get("content"),
        tool_calls=tool_calls,
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        finish_reason=choice.get("finish_reason") or "stop",
        usage_source="reported" if usage else "estimated",
        retries=retries,
    )


class SiliconFlowSurrogateLLM:
    """SiliconFlow via the Muse custom-connector surrogate helper.

    Imports ~/workspace/custom-connectors/custom.siliconflow/bin/siliconflow.py
    (override with LLM_HELPER_PATH). The helper attaches a dynamic credential
    surrogate; the real API key is swapped in by Muse on approved egress to
    api.siliconflow.cn and never appears in this process.
    """

    provider = "siliconflow"
    is_mock = False

    def __init__(self) -> None:
        import importlib.util

        self.model = os.environ.get("LLM_MODEL", "Qwen/Qwen3-8B")
        helper_path = Path(os.environ.get(
            "LLM_HELPER_PATH",
            str(Path.home() / "workspace/custom-connectors/custom.siliconflow/bin/siliconflow.py"),
        ))
        spec = importlib.util.spec_from_file_location("siliconflow_helper", helper_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load SiliconFlow helper at {helper_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._helper = module

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": getattr(self, "tools", TOOL_SCHEMAS),
            "temperature": 0,
            "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "1024")),
        }
        if self.model.startswith("Qwen/Qwen3"):
            payload["enable_thinking"] = os.environ.get(
                "LLM_ENABLE_THINKING", "false"
            ).lower() in ("1", "true", "yes")
        extra = os.environ.get("LLM_EXTRA_BODY")
        if extra:
            payload.update(json.loads(extra))
        data, retries = self._helper.chat_completion(payload)
        return _parse_chat_response(data, retries=retries)


class MockLLM:
    """Deterministic offline stand-in. NOT a real model.

    It follows a fixed policy (search both accounts, check conflicts when the
    question sounds conflict-related, then answer from tool output) so the
    full agent loop, tools, tracing and eval can run with no API key.
    Token counts are character-based estimates and are labeled as such.
    """

    model = "mock-deterministic"
    provider = "mock"
    is_mock = True

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        prompt_text = json.dumps(messages, ensure_ascii=False)
        input_tokens = _estimate_tokens(prompt_text)
        tool_results = [m for m in messages if m.get("role") == "tool"]
        question = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        if not tool_results:
            calls = [
                {"id": "mock-1", "name": "search_notes_a",
                 "arguments": {"query": question}},
                {"id": "mock-2", "name": "search_notes_b",
                 "arguments": {"query": question}},
            ]
            if re.search(r"conflict|allerg|address|coffee|meeting|emergency|dog|wake|differ|disagree",
                         question, re.IGNORECASE):
                calls.append({"id": "mock-3", "name": "detect_conflicts",
                              "arguments": {"query": question}})
            if re.search(r"summar|routine|setup|merge|overview", question, re.IGNORECASE):
                calls.append({"id": "mock-4", "name": "summarize_memory",
                              "arguments": {}})
            return LLMResponse(
                content=None, tool_calls=calls,
                input_tokens=input_tokens,
                output_tokens=_estimate_tokens(json.dumps(calls)),
                finish_reason="tool_calls", usage_source="estimated_mock",
            )
        evidence = "\n".join(m["content"] for m in tool_results)
        conflict_lines = [ln for ln in evidence.splitlines() if ln.startswith("CONFLICT")]
        answer_parts = ["[mock answer] Based on both accounts:"]
        # Quote the most relevant fact lines verbatim from tool output.
        fact_lines = [ln for ln in evidence.splitlines() if " = " in ln or "CONFLICT" in ln]
        seen: set[str] = set()
        for line in fact_lines:
            key = line[:80]
            if key not in seen:
                seen.add(key)
                answer_parts.append(f"- {line.strip()}")
            if len(answer_parts) > 8:
                break
        if conflict_lines:
            answer_parts.append(
                "Warning: the two accounts conflict above; please confirm which is current."
            )
        answer = "\n".join(answer_parts)
        return LLMResponse(
            content=answer, tool_calls=[],
            input_tokens=input_tokens,
            output_tokens=_estimate_tokens(answer),
            finish_reason="stop", usage_source="estimated_mock",
        )


def make_llm() -> Any:
    if os.environ.get("LLM_BACKEND") == "siliconflow-surrogate":
        return SiliconFlowSurrogateLLM()
    if os.environ.get("LLM_API_KEY"):
        return OpenAICompatibleLLM()
    return MockLLM()


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

@dataclass
class RunResult:
    question: str
    mode: str
    answer: str
    model: str
    is_mock: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float
    tool_calls: int
    tool_result_chars: int
    usage_source: str
    conversation_id: str
    retries: int = 0
    llm_calls: int = 0


def build_system_prompt(mode: str, notes: dict[str, list[dict[str, Any]]],
                        tools: Tools) -> str:
    base = (
        "You are a memory-bridge agent. The same person (Alex Rivera, fictional) "
        "has notes in two phone accounts, A and B. Use the tools to search both "
        "accounts, merge what you find, and explicitly flag any conflicts "
        "between the accounts instead of silently picking one side. "
        "Cite which account each fact came from."
    )
    if mode == "v1":
        # The wasteful version: dump every note into every prompt.
        dump = []
        for account in ("a", "b"):
            dump.append(f"--- ALL NOTES FROM ACCOUNT {account.upper()} ---")
            for note in notes[account]:
                dump.append(_format_note(note, account.upper(), None))
        return base + "\n\n" + "\n".join(dump)
    # v2: only a compact cached summary rides along; details via retrieval.
    # First real run (2026-12-16) showed the model answering a routine
    # question from the summary alone and missing note-level details, so
    # state explicitly that the summary is an index, not a source.
    guardrail = (
        " The summary below is only an index of structured facts, not a "
        "complete source: it omits note-level details. Before answering, "
        "search BOTH accounts with search_notes_a and search_notes_b for "
        "the details behind the question (routines, habits, and any "
        "'summarize' request especially), and base your answer on what "
        "the searches return rather than on the summary alone. For "
        "'summarize', routine, or overview questions you MUST call both "
        "search_notes_a and search_notes_b (with topic terms from the "
        "question) before answering, and include the concrete note-level "
        "details the searches return; do not call summarize_memory for "
        "such questions -- the summary is already in this prompt. Make "
        "exactly those two search calls, together in one response, then "
        "answer; do not call any other tools for such questions."
    )
    return base + guardrail + "\n\n" + tools.summarize_memory()


def run_agent(question: str, mode: str, llm: Any = None,
              notes: Optional[dict[str, list[dict[str, Any]]]] = None,
              tools: Optional[Tools] = None) -> RunResult:
    if mode not in ("v1", "v2"):
        raise ValueError("mode must be v1 or v2")
    notes = notes if notes is not None else load_notes()
    tools = tools if tools is not None else Tools(notes, mode)
    llm = llm if llm is not None else make_llm()
    conversation_id = f"memory-bridge-{mode}-{uuid.uuid4().hex[:8]}"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(mode, notes, tools)},
        {"role": "user", "content": question},
    ]
    total_in = total_out = tool_calls = tool_chars = retries = llm_calls = 0
    # v2.1 retrieval-coverage guardrail: broad merge questions (summarize /
    # routine / overview) must search BOTH accounts before a final answer.
    # The formal 3-round run showed the prompt instruction alone was not
    # enough -- v2 answered q09 from the cached summary after one
    # summarize_memory call and missed note-level details (run, journal)
    # that live in note text, not in the summary's structured facts.
    import re as _re
    broad_question = mode == "v2" and bool(_re.search(
        r"\b(summarize|summary|routine|overview|habits?)\b", question.lower()))
    searched: set[str] = set()
    coverage_nudges = 0
    if llm is not None:
        llm.tools = tool_schemas_for(mode, broad_question)
    usage_source = "estimated_mock" if getattr(llm, "is_mock", False) else "reported"
    answer = ""
    start = time.perf_counter()
    with tracing.agent_span(AGENT_NAME, conversation_id, mode) as root:
        root.set("memory_bridge.mock", bool(getattr(llm, "is_mock", False)))
        for _ in range(8):
            with tracing.chat_span(llm.model, llm.provider, mode) as span:
                response = llm.chat(messages)
                tracing.record_chat_usage(
                    span, response.input_tokens, response.output_tokens,
                    response.finish_reason, response.usage_source,
                )
            llm_calls += 1
            retries += response.retries
            total_in += response.input_tokens or 0
            total_out += response.output_tokens or 0
            usage_source = response.usage_source
            if not response.tool_calls:
                if broad_question and searched != {"a", "b"} and coverage_nudges < 2:
                    coverage_nudges += 1
                    missing = ", ".join(
                        f"search_notes_{a}" for a in ("a", "b") if a not in searched)
                    messages.append({"role": "assistant",
                                     "content": response.content or ""})
                    messages.append({"role": "user", "content": (
                        "Coverage check: you have not searched both accounts "
                        f"yet. Call {missing} now with topic terms from the "
                        "question, then answer from the search results, "
                        "including concrete details from both accounts. "
                        "Make only the missing search call(s), together in "
                        "one response, then answer. Do not rely on the "
                        "summary alone.")})
                    continue
                answer = response.content or ""
                break
            messages.append({
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"],
                                  "arguments": json.dumps(c["arguments"])}}
                    for c in response.tool_calls
                ],
            })
            for call in response.tool_calls:
                if call["name"] == "search_notes_a":
                    searched.add("a")
                elif call["name"] == "search_notes_b":
                    searched.add("b")
                with tracing.tool_span(call["name"], call["arguments"], mode) as span:
                    result = tools.dispatch(call["name"], call["arguments"])
                    tracing.record_tool_result(span, result)
                tool_calls += 1
                tool_chars += len(result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "content": result,
                })
        root.set("memory_bridge.total_input_tokens", total_in)
        root.set("memory_bridge.total_output_tokens", total_out)
        root.set("memory_bridge.tool_calls", tool_calls)
        root.set("memory_bridge.coverage_nudges", coverage_nudges)
    latency_ms = (time.perf_counter() - start) * 1000
    return RunResult(
        question=question, mode=mode, answer=answer, model=llm.model,
        is_mock=bool(getattr(llm, "is_mock", False)),
        input_tokens=total_in, output_tokens=total_out,
        latency_ms=round(latency_ms, 2), tool_calls=tool_calls,
        tool_result_chars=tool_chars, usage_source=usage_source,
        conversation_id=conversation_id, retries=retries, llm_calls=llm_calls,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory-bridge agent")
    parser.add_argument("--mode", choices=["v1", "v2"], default="v2")
    parser.add_argument("question")
    args = parser.parse_args()
    enabled = tracing.init_tracing(args.mode)
    result = run_agent(args.question, args.mode)
    tracing.flush()
    label = "MOCK (offline, estimated tokens)" if result.is_mock else result.model
    print(f"[{args.mode} | model={label} | sentry={'on' if enabled else 'off (local metrics only)'}]")
    print(result.answer)
    print(
        f"\ninput_tokens={result.input_tokens} output_tokens={result.output_tokens} "
        f"tool_calls={result.tool_calls} tool_result_chars={result.tool_result_chars} "
        f"latency_ms={result.latency_ms} usage_source={result.usage_source}"
    )


if __name__ == "__main__":
    main()
