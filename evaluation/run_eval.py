"""
LexRAG — evaluation harness.

Runs the golden set through the pipeline and reports:
  - top-1 / top-3 retrieval accuracy (is an expected section in the top-1 / top-3 hits?)
  - hallucination rate (queries whose IRAC cited an unverified section)
  - latency (mean + p95)

The metric functions are pure and take a `runner` callable so they can be unit
tested offline with a fake. The CLI uses the real pipeline.

Usage:
    python -m evaluation.run_eval --llm-prefer groq
    python -m evaluation.run_eval --golden evaluation/golden_set.json --top-k 5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN = EVAL_DIR / "golden_set.json"
RESULTS_DIR = EVAL_DIR / "results"


# ── Pure metric logic ─────────────────────────────────────────────────────────

def load_golden_set(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    return data["items"] if isinstance(data, dict) else data


def evaluate_item(item: dict, runner, top_k: int = 5) -> dict:
    """Run one golden item through `runner` and score it.

    `runner(query, act_short, act_year, top_k) -> (hits, unverified, latency)`
      hits        : list[str] of retrieved section numbers, in rank order
      unverified  : list[str] of hallucinated (unverified) section numbers
      latency     : float seconds
    """
    expected = set(item["expected_sections"])
    hits, unverified, latency = runner(
        item["query"], item.get("act_short"), item.get("act_year"), top_k
    )
    return {
        "id": item["id"],
        "query": item["query"],
        "expected": sorted(expected),
        "hits": hits,
        "top1": bool(set(hits[:1]) & expected),
        "top3": bool(set(hits[:3]) & expected),
        "hallucinated": bool(unverified),
        "unverified": unverified,
        "latency": round(float(latency), 3),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, math.ceil(pct * len(s)) - 1)
    return round(s[k], 3)


def aggregate(per_item: list[dict]) -> dict:
    n = len(per_item)
    if n == 0:
        return {"n": 0}
    lat = [r["latency"] for r in per_item]
    return {
        "n": n,
        "top1_accuracy": round(sum(r["top1"] for r in per_item) / n, 3),
        "top3_accuracy": round(sum(r["top3"] for r in per_item) / n, 3),
        "hallucination_rate": round(sum(r["hallucinated"] for r in per_item) / n, 3),
        "latency_mean": round(sum(lat) / n, 3),
        "latency_p95": _percentile(lat, 0.95),
    }


def run_eval(items: list[dict], runner, top_k: int = 5) -> dict:
    """Evaluate all items with `runner`; returns {metrics, per_item}."""
    per_item = [evaluate_item(it, runner, top_k) for it in items]
    return {"metrics": aggregate(per_item), "per_item": per_item}


# ── Real pipeline runner ──────────────────────────────────────────────────────

def make_pipeline_runner(llm_prefer: str = "groq", sleep: float = 0.0):
    """Returns a runner backed by the real pipeline (run_query_safe)."""
    from reasoning.pipeline import run_query_safe

    def runner(query, act_short, act_year, top_k):
        start = time.time()
        result, err = run_query_safe(query, act_short, act_year, top_k, llm_prefer)
        if sleep:
            time.sleep(sleep)  # be gentle with cloud LLM rate limits
        if err or result is None:
            return [], [], time.time() - start
        hits = [h.section_num for h in result.retrieval.results]
        unverified = list(result.irac.unverified_sections or [])
        return hits, unverified, result.elapsed_seconds

    return runner


def make_retrieval_runner():
    """Returns a runner that uses ONLY retrieval (no LLM) — fast and free, for
    measuring top-1/top-3 accuracy at scale without hitting cloud rate limits.
    Hallucination is always reported empty (needs the LLM)."""
    from retrieval.pipeline import retrieve

    def runner(query, act_short, act_year, top_k):
        start = time.time()
        r = retrieve(query, act_short=act_short, act_year=act_year, top_k=top_k)
        hits = [h.section_num for h in r.results]
        return hits, [], round(time.time() - start, 3)

    return runner


# ── Index coverage (separates "not indexed" from "ranking" failures) ──────────

def load_indexed_sections(act_short: str, act_year: str) -> set:
    """Set of section numbers actually present in an act's index."""
    from indexing.vector_store import VectorStore
    vs = VectorStore()
    name = vs.collection_name_for(act_short, act_year)
    try:
        col = vs.client.get_collection(name)
        return {m["section_num"] for m in col.get(include=["metadatas"])["metadatas"]}
    except Exception:
        return set()


def coverage_report(items: list[dict]) -> dict:
    """For each item, is at least one expected section present in the index?"""
    cache: dict[tuple, set] = {}
    covered = 0
    missing = []
    for it in items:
        key = (it.get("act_short"), it.get("act_year"))
        if key not in cache:
            cache[key] = load_indexed_sections(*key)
        if set(it["expected_sections"]) & cache[key]:
            covered += 1
        else:
            missing.append(it["id"])
    n = len(items)
    return {"n": n, "covered": covered,
            "coverage_rate": round(covered / n, 3) if n else 0.0,
            "missing_ids": missing}


# ── Reporting ─────────────────────────────────────────────────────────────────

def format_table(report: dict) -> str:
    m = report["metrics"]
    lines = []
    lines.append("=" * 64)
    lines.append("LexRAG Evaluation")
    lines.append("=" * 64)
    lines.append(f"{'id':<8}{'top1':<6}{'top3':<6}{'halluc':<8}{'lat(s)':<8}expected→hits")
    lines.append("-" * 64)
    for r in report["per_item"]:
        lines.append(
            f"{r['id']:<8}"
            f"{('✓' if r['top1'] else '·'):<6}"
            f"{('✓' if r['top3'] else '·'):<6}"
            f"{('!' if r['hallucinated'] else '·'):<8}"
            f"{r['latency']:<8}"
            f"{','.join(r['expected'])} → {','.join(r['hits'][:3]) or '—'}"
        )
    lines.append("-" * 64)
    lines.append(
        f"n={m['n']}  top1={m['top1_accuracy']:.0%}  top3={m['top3_accuracy']:.0%}  "
        f"hallucination={m['hallucination_rate']:.0%}  "
        f"latency mean={m['latency_mean']}s p95={m['latency_p95']}s"
    )
    lines.append("=" * 64)
    return "\n".join(lines)


def save_results(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"{ts}.json"
    path.write_text(json.dumps(report, indent=2))
    # Also keep a stable 'latest.json' for the dashboard.
    (RESULTS_DIR / "latest.json").write_text(json.dumps(report, indent=2))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LexRAG golden-set evaluation.")
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument("--llm-prefer", default=os.environ.get("LLM_PREFER", "groq"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.0, help="pause between queries (rate limits)")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="measure retrieval accuracy without the LLM (fast, no rate limits)")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    items = load_golden_set(args.golden)
    runner = (make_retrieval_runner() if args.retrieval_only
              else make_pipeline_runner(llm_prefer=args.llm_prefer, sleep=args.sleep))
    report = run_eval(items, runner, top_k=args.top_k)
    print(format_table(report))

    cov = coverage_report(items)
    print(f"\nIndex coverage: {cov['covered']}/{cov['n']} "
          f"({cov['coverage_rate']:.0%}) golden items have an expected section in the index"
          + (f" · missing: {', '.join(cov['missing_ids'])}" if cov["missing_ids"] else ""))
    if args.retrieval_only:
        print("(retrieval-only run — hallucination rate not measured)")

    path = save_results(report)
    print(f"\nSaved → {path}")


if __name__ == "__main__":
    main()
