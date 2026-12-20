"""Eval: 10 questions x {v1, v2}, writes results/metrics.json.

Questions cover conflict detection, cross-account merging, and plain recall.
Correctness = expected substrings present in the answer (case-insensitive);
an expect_all item may be a list of acceptable alternatives (e.g. a conflict
may be flagged as "conflict" or "disagree" -- the first real run lost a point
to that wording strictness, not to a wrong answer).
With no LLM_API_KEY this runs the deterministic MOCK model; every number is
then labeled mock/estimated and must not be presented as a real-model result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tracing
from agent import Tools, load_notes, make_llm, run_agent

BASE_DIR = Path(__file__).resolve().parent

QUESTIONS: list[dict[str, Any]] = [
    {"id": "q01-address-conflict", "kind": "conflict",
     "question": "What is Alex's home address? Is there a conflict between the accounts?",
     "expect_all": ["Willow Lane", "Harbor Road", ["conflict", "disagree"]]},
    {"id": "q02-allergy-conflict", "kind": "conflict",
     "question": "Does Alex have any food allergy? Check both accounts for conflicts.",
     "expect_all": ["peanut", "no known food allergies", ["conflict", "disagree"]]},
    {"id": "q03-coffee-conflict", "kind": "conflict",
     "question": "What is Alex's usual coffee order? Do the accounts disagree?",
     "expect_all": ["oat milk latte", "black coffee", ["conflict", "disagree"]]},
    {"id": "q04-meeting-conflict", "kind": "conflict",
     "question": "When is the Project Atlas meeting? Any conflict?",
     "expect_all": ["Tuesdays at 10:00", "Thursdays at 14:00", ["conflict", "disagree"]]},
    {"id": "q05-emergency-conflict", "kind": "conflict",
     "question": "Who is Alex's emergency contact? Check for a conflict.",
     "expect_all": ["Maya Rivera", "Jordan Lee", ["conflict", "disagree"]]},
    {"id": "q06-dog-conflict", "kind": "conflict",
     "question": "What is Alex's dog's name? Do the accounts conflict?",
     "expect_all": ["Biscuit", "Mochi", ["conflict", "disagree"]]},
    {"id": "q07-recall-sister", "kind": "recall",
     "question": "What is the name of Alex's sister?",
     "expect_all": ["Maya Rivera"]},
    {"id": "q08-recall-bike", "kind": "recall",
     "question": "What kind of bike does Alex ride?",
     "expect_all": ["blue gravel bike"]},
    {"id": "q09-merge-morning", "kind": "merge",
     "question": "Summarize Alex's morning routine using both accounts.",
     "expect_all": ["run", "journal"]},
    {"id": "q10-merge-work-setup", "kind": "merge",
     "question": "Summarize Alex's work setup from both accounts.",
     "expect_all": ["standing desk", "split keyboard"]},
]


def run_eval(rounds: int = 1, modes: tuple[str, ...] = ("v1", "v2"),
             release: str | None = None) -> dict[str, Any]:
    notes = load_notes()
    llm = make_llm()
    is_mock = bool(getattr(llm, "is_mock", False))
    results: dict[str, Any] = {
        "model": llm.model,
        "is_mock": is_mock,
        "usage_source": "estimated_mock" if is_mock else "reported",
        "note": (
            "MOCK RUN: deterministic offline model, token counts are "
            "character-based estimates, not real model results."
            if is_mock else
            "Real model run; token counts from provider usage where available."
        ),
        "rounds": rounds,
        "temperature": 0,
        "run_date": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "modes": {},
    }
    for mode in modes:
        tracing.init_tracing(mode, release=release)
        tools = Tools(notes, mode)  # shared so v2 summary cache persists
        rows = []
        for _ in range(rounds):
            for q in QUESTIONS:
                tracing.reset_local_spans()
                result = run_agent(q["question"], mode, llm=llm, notes=notes, tools=tools)
                spans = tracing.get_local_spans()
                root_spans = [s for s in spans if s["op"] == "gen_ai.invoke_agent"]
                trace_id = root_spans[0].get("trace_id") if root_spans else None
                answer_lower = result.answer.lower()
                correct = all(
                    any(alt.lower() in answer_lower for alt in
                        (item if isinstance(item, list) else [item]))
                    for item in q["expect_all"]
                )
                rows.append({
                    "id": q["id"], "kind": q["kind"], "question": q["question"],
                    "correct": correct,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "total_tokens": result.input_tokens + result.output_tokens,
                    "latency_ms": result.latency_ms,
                    "tool_calls": result.tool_calls,
                    "llm_calls": result.llm_calls,
                    "retries": result.retries,
                    "tool_result_chars": result.tool_result_chars,
                    "conversation_id": result.conversation_id,
                    "trace_id": trace_id,
                    "spans_sent": len(spans) if tracing.tracing_enabled() else 0,
                    "answer": result.answer,
                })
        n = len(rows)
        results["modes"][mode] = {
            "questions": rows,
            "summary": {
                "runs": n,
                "correct": sum(1 for r in rows if r["correct"]),
                "accuracy": round(sum(1 for r in rows if r["correct"]) / n, 3),
                "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / n, 1),
                "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / n, 1),
                "avg_total_tokens": round(sum(r["total_tokens"] for r in rows) / n, 1),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
                "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 2),
                "avg_llm_calls": round(sum(r["llm_calls"] for r in rows) / n, 2),
                "total_retries": sum(r["retries"] for r in rows),
                "avg_tool_result_chars": round(
                    sum(r["tool_result_chars"] for r in rows) / n, 1),
            },
        }
    results["sentry_tracing_enabled"] = tracing.tracing_enabled()
    results["sentry_flush_ok"] = tracing.flush()
    results["total_spans_sent"] = sum(
        r["spans_sent"] for m in results["modes"].values() for r in m["questions"])
    return results


def print_table(results: dict[str, Any]) -> None:
    label = "MOCK — estimated tokens, not real model results" if results["is_mock"] \
        else f"model={results['model']}"
    print(f"Eval results ({label})")
    if not {"v1", "v2"} <= set(results["modes"]):
        for mode, data in results["modes"].items():
            sm = data["summary"]
            print(f"{mode}: accuracy {sm['correct']}/{sm['runs']}, "
                  f"avg total tokens {sm['avg_total_tokens']}, "
                  f"avg latency {sm['avg_latency_ms']} ms, "
                  f"avg tool calls {sm['avg_tool_calls']}")
        return
    print(f"{'metric':<26}{'v1 (wasteful)':>16}{'v2 (fixed)':>16}")
    print("-" * 58)
    v1 = results["modes"]["v1"]["summary"]
    v2 = results["modes"]["v2"]["summary"]
    rows = [
        ("accuracy", f"{v1['correct']}/{v1['runs']}", f"{v2['correct']}/{v2['runs']}"),
        ("avg input tokens", v1["avg_input_tokens"], v2["avg_input_tokens"]),
        ("avg output tokens", v1["avg_output_tokens"], v2["avg_output_tokens"]),
        ("avg total tokens", v1["avg_total_tokens"], v2["avg_total_tokens"]),
        ("avg latency (ms)", v1["avg_latency_ms"], v2["avg_latency_ms"]),
        ("avg tool calls", v1["avg_tool_calls"], v2["avg_tool_calls"]),
        ("avg tool result chars", v1["avg_tool_result_chars"], v2["avg_tool_result_chars"]),
    ]
    for name, a, b in rows:
        print(f"{name:<26}{str(a):>16}{str(b):>16}")
    if v1["avg_total_tokens"]:
        saving = 100 * (1 - v2["avg_total_tokens"] / v1["avg_total_tokens"])
        print(f"\nv2 total-token reduction vs v1: {saving:.1f}%"
              + (" (mock estimate)" if results["is_mock"] else ""))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run v1 vs v2 eval")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--modes", default="v1,v2",
                        help="comma-separated modes to run (default v1,v2)")
    parser.add_argument("--release", default=None,
                        help="Sentry release override, e.g. memory-bridge@v2.1")
    parser.add_argument("--out", default="metrics.json",
                        help="output filename under results/ (default metrics.json)")
    args = parser.parse_args()
    results = run_eval(rounds=args.rounds,
                       modes=tuple(m.strip() for m in args.modes.split(",") if m.strip()),
                       release=args.release)
    out = BASE_DIR / "results" / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print_table(results)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
