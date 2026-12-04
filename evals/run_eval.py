"""Evaluate retrieval and answer quality for Standard RAG vs Agent mode.

Usage:  NVIDIA_API_KEY=nvapi-... python evals/run_eval.py [--modes standard agent] [--model ...]

Metrics per mode:
  retrieval hit  - did the chunks the answer was built from include a gold window?
  correct        - LLM judge: does the answer match the reference? (structured output)
  grounded       - LLM judge: is every claim supported by the retrieved passages?
  latency, tool calls
Writes evals/results.md.
"""

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backend as b  # noqa: E402


class Judgement(BaseModel):
    correct: bool = Field(description="True if the answer agrees with the reference answer on the key facts")
    grounded: bool = Field(description="True if every factual claim in the answer is supported by the passages")
    reason: str = Field(description="One short sentence explaining the verdict")


JUDGE_PROMPT = """You are grading a question-answering system over a video transcript.

Question: {question}
Reference answer: {reference}

Passages the system retrieved:
{passages}

System answer:
{answer}

Grade strictly. `correct`: the answer states the reference's key facts (extra correct detail is fine;
if the reference says the info is not in the video, the answer must say it doesn't know).
`grounded`: nothing in the answer contradicts or goes beyond the passages."""


def answer(mode: str, url: str, question: str, key: str, model: str):
    if mode == "agent":
        text, steps, sources = b.run_agent(url, question, key, model_name=model)
        return text, sources, len(steps)
    text, sources = b.run_rag(url, question, key, model_name=model)
    return text, sources, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["standard", "agent"], choices=["standard", "agent"])
    ap.add_argument("--model", default=b.DEFAULT_MODEL)
    ap.add_argument("--judge-model", default=b.DEFAULT_MODEL)
    args = ap.parse_args()

    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key:
        sys.exit("Set NVIDIA_API_KEY first.")
    data = json.loads((ROOT / "evals" / "dataset.json").read_text(encoding="utf-8"))
    url, items = data["video_url"], data["items"]

    rows, summary = [], {}
    for mode in args.modes:
        stats = {"hit": 0, "hit_n": 0, "correct": 0, "grounded": 0, "latency": 0.0, "tools": 0}
        for item in items:
            t = time.time()
            text, sources, n_tools = answer(mode, url, item["question"], key, args.model)
            latency = time.time() - t
            starts = {d.metadata.get("start_seconds") for d in sources}
            hit = None
            if item["gold_starts"]:
                hit = bool(starts & set(item["gold_starts"]))
                stats["hit"] += hit
                stats["hit_n"] += 1
            verdict = b.structured_invoke(key, args.judge_model, Judgement, JUDGE_PROMPT.format(
                question=item["question"], reference=item["reference"],
                passages=b._format_chunks(sources)[:6000], answer=text,
            ))
            stats["correct"] += verdict.correct
            stats["grounded"] += verdict.grounded
            stats["latency"] += latency
            stats["tools"] += n_tools
            rows.append((mode, item["id"], hit, verdict, latency, n_tools))
            mark = lambda v: "✓" if v else ("–" if v is None else "✗")  # noqa: E731
            print(f"{mode:8} {item['id']:13} hit={mark(hit)} correct={mark(verdict.correct)} "
                  f"grounded={mark(verdict.grounded)} {latency:5.1f}s tools={n_tools}  {verdict.reason[:70]}")
        n = len(items)
        summary[mode] = {
            "retrieval hit": f"{stats['hit']}/{stats['hit_n']}",
            "correct": f"{stats['correct']}/{n}",
            "grounded": f"{stats['grounded']}/{n}",
            "avg latency": f"{stats['latency'] / n:.1f}s",
            "avg tool calls": f"{stats['tools'] / n:.1f}",
        }

    write_report(summary, rows, args, len(items))
    print("\n" + json.dumps(summary, indent=2))


def write_report(summary, rows, args, n_items) -> None:
    mark = lambda v: "✓" if v else ("–" if v is None else "✗")  # noqa: E731
    lines = [
        "# Eval results",
        "",
        f"Run {date.today().isoformat()} · answer model `{args.model}` · judge `{args.judge_model}` · "
        f"{n_items} hand-written questions (1 unanswerable) from `evals/dataset.json`.",
        "",
        "| Metric | " + " | ".join(summary) + " |",
        "| --- | " + " | ".join("---" for _ in summary) + " |",
    ]
    for metric in next(iter(summary.values())):
        lines.append(f"| {metric} | " + " | ".join(summary[m][metric] for m in summary) + " |")
    lines += ["", "| Mode | Question | Retrieval hit | Correct | Grounded | Latency | Judge's reason |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for mode, qid, hit, v, lat, _ in rows:
        lines.append(f"| {mode} | {qid} | {mark(hit)} | {mark(v.correct)} | {mark(v.grounded)} | {lat:.1f}s | {v.reason} |")
    lines += ["", "The judge is an LLM grading against hand-written references, so treat single "
              "results as indicative; the same model answering and judging can be lenient."]
    (ROOT / "evals" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
