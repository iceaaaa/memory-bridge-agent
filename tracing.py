"""Sentry Agent Tracing instrumentation (manual, sentry-sdk 3.x conventions).

Design goals:
- Works with NO Sentry account: when SENTRY_DSN is unset (or sentry-sdk is
  not installed) every span is a local no-op that still records timing and
  attributes, so eval metrics are available offline.
- When SENTRY_DSN is set, emits real GenAI spans following Sentry's
  documented conventions:
    gen_ai.invoke_agent  (one per agent run)
    gen_ai.chat          (one per model call, with token usage)
    gen_ai.execute_tool  (one per tool call)
  with gen_ai.* attributes, a conversation id grouping the run, and
  release/environment distinguishing v1 from v2.

Nothing here fabricates traces: local records are labeled local, and real
Sentry spans are only created when a DSN is configured.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

try:  # sentry-sdk is optional; the project runs without it.
    import sentry_sdk
except Exception:  # pragma: no cover - depends on environment
    sentry_sdk = None  # type: ignore[assignment]

_state: dict[str, Any] = {
    "enabled": False,
    "mode": None,
    "local_spans": [],
    "last_flush_pending": None,
}


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from a project-local .env (never overrides env).

    The .env file is gitignored and holds the Sentry DSN locally; it is
    never committed or printed.
    """
    from pathlib import Path

    env_path = Path(__file__).resolve().parent / ".env"
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def init_tracing(mode: str, release: str | None = None) -> bool:
    """Initialize Sentry if SENTRY_DSN is set. Returns True if enabled."""
    _state["mode"] = mode
    # An explicitly empty SENTRY_DSN disables Sentry (tests rely on this);
    # only fall back to .env when the variable is entirely unset.
    if "SENTRY_DSN" not in os.environ:
        _load_dotenv()
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if not dsn or sentry_sdk is None:
        _state["enabled"] = False
        return False
    kwargs: dict[str, Any] = dict(
        dsn=dsn,
        traces_sample_rate=1.0,
        release=release or f"memory-bridge@{mode}",
        environment=mode,
    )
    try:
        # sentry-sdk 3.x replaced send_default_pii with data_collection.
        sentry_sdk.init(data_collection={"user_info": False}, **kwargs)
    except TypeError:
        sentry_sdk.init(send_default_pii=False, **kwargs)
    _state["enabled"] = True
    return True


def tracing_enabled() -> bool:
    return bool(_state["enabled"])


def reset_local_spans() -> None:
    _state["local_spans"] = []


def get_local_spans() -> list[dict[str, Any]]:
    return list(_state["local_spans"])


def flush(timeout: float = 10.0) -> bool:
    """Flush pending Sentry events. Returns True if nothing is left pending."""
    if not (_state["enabled"] and sentry_sdk is not None):
        return True
    pending: dict[str, Any] = {}

    def _cb(remaining: int, _timeout: float) -> None:
        # NOTE: the SDK callback reports events pending 0.1s into the
        # flush, not what remains at the end; kept for diagnostics only.
        pending["remaining"] = remaining

    start = time.perf_counter()
    try:
        try:
            sentry_sdk.flush(timeout=timeout, callback=_cb)
        except TypeError:  # older SDK without callback support
            sentry_sdk.flush(timeout=timeout)
    except Exception:
        return False
    _state["last_flush_pending"] = pending.get("remaining")
    # flush() blocks for the full timeout only if events are stuck.
    return (time.perf_counter() - start) < timeout


def last_flush_pending() -> Optional[int]:
    return _state.get("last_flush_pending")


def _set(span: Any, key: str, value: Any) -> None:
    """Set a span attribute across sentry-sdk 3.x API variants."""
    if span is None or value is None:
        return
    for method in ("set_attribute", "set_data"):
        fn = getattr(span, method, None)
        if callable(fn):
            try:
                fn(key, value)
                return
            except Exception:
                continue


class _SpanHandle:
    """Uniform handle for real Sentry spans and local no-op spans."""

    def __init__(self, record: dict[str, Any], sentry_span: Any = None):
        self.record = record
        self._sentry_span = sentry_span

    def set(self, key: str, value: Any) -> None:
        self.record["attributes"][key] = value
        _set(self._sentry_span, key, value)


@contextmanager
def _span(op: str, name: str, attributes: dict[str, Any]) -> Iterator[_SpanHandle]:
    record: dict[str, Any] = {
        "op": op,
        "name": name,
        "attributes": dict(attributes),
        "duration_ms": None,
        "status": "ok",
        "source": "sentry" if _state["enabled"] else "local",
    }
    start = time.perf_counter()
    sentry_cm = None
    sentry_span = None
    if _state["enabled"] and sentry_sdk is not None:
        try:
            # sentry-sdk 3.x: start_span(name, attributes); the op travels
            # as the "sentry.op" attribute. 2.x took op= as a kwarg.
            attrs = {**attributes, "sentry.op": op}
            try:
                sentry_cm = sentry_sdk.start_span(name=name, attributes=attrs)
            except TypeError:
                sentry_cm = sentry_sdk.start_span(op=op, name=name)
                for key, value in attributes.items():
                    _set(sentry_cm, key, value)
            sentry_span = sentry_cm.__enter__()
            record["trace_id"] = getattr(sentry_span, "trace_id", None)
            record["span_id"] = getattr(sentry_span, "span_id", None)
        except Exception:
            sentry_cm = None
            sentry_span = None
    handle = _SpanHandle(record, sentry_span)
    try:
        yield handle
    except Exception as exc:
        record["status"] = "error"
        record["attributes"]["error.type"] = type(exc).__name__
        _set(sentry_span, "error.type", type(exc).__name__)
        raise
    finally:
        record["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
        _state["local_spans"].append(record)
        if sentry_cm is not None:
            try:
                sentry_cm.__exit__(None, None, None)
            except Exception:
                pass


@contextmanager
def agent_span(agent_name: str, conversation_id: str, mode: str) -> Iterator[_SpanHandle]:
    """Root span for one agent run; groups the conversation in Sentry."""
    if _state["enabled"] and sentry_sdk is not None:
        # sentry-sdk 3.x: scope.set_conversation_id(); older: module-level.
        try:
            scope = sentry_sdk.get_current_scope()
            scope.set_conversation_id(conversation_id)
        except Exception:
            setter = getattr(sentry_sdk, "set_conversation_id", None)
            if callable(setter):
                try:
                    setter(conversation_id)
                except Exception:
                    pass
    attrs = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": agent_name,
        "gen_ai.conversation.id": conversation_id,
        "memory_bridge.mode": mode,
    }
    with _span("gen_ai.invoke_agent", f"invoke_agent {agent_name}", attrs) as handle:
        yield handle


@contextmanager
def chat_span(model: str, provider: str, mode: str) -> Iterator[_SpanHandle]:
    """Span for one model call. Set token usage on the handle afterwards."""
    attrs = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        "memory_bridge.mode": mode,
    }
    with _span("gen_ai.chat", f"chat {model}", attrs) as handle:
        yield handle


def record_chat_usage(
    handle: _SpanHandle,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    finish_reason: Optional[str] = None,
    usage_source: str = "reported",
) -> None:
    if input_tokens is not None:
        handle.set("gen_ai.usage.input_tokens", int(input_tokens))
    if output_tokens is not None:
        handle.set("gen_ai.usage.output_tokens", int(output_tokens))
    if finish_reason:
        handle.set("gen_ai.response.finish_reasons", [finish_reason])
    # Honesty label: "reported" = provider usage, "estimated_mock" = offline
    # character-based estimate from the mock model. Never mix the two up.
    handle.set("memory_bridge.usage_source", usage_source)


@contextmanager
def tool_span(tool_name: str, arguments: dict[str, Any], mode: str) -> Iterator[_SpanHandle]:
    """Span for one tool execution."""
    attrs = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": tool_name,
        "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False)[:500],
        "memory_bridge.mode": mode,
    }
    with _span("gen_ai.execute_tool", f"execute_tool {tool_name}", attrs) as handle:
        yield handle


def record_tool_result(handle: _SpanHandle, result_text: str) -> None:
    handle.set("memory_bridge.tool_result_chars", len(result_text))
    handle.set("gen_ai.tool.call.result", result_text[:500])
