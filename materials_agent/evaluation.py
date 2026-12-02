"""Repeatable offline evaluation for retrieval, Agent dialogues, and numerical results."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from .retrieval import INDEX
from .semantic_search import SEMANTIC_MODES


def evaluate(cases: list[dict], mode: str) -> dict:
    if mode in SEMANTIC_MODES:
        INDEX.vectors
    results = []
    for case in cases:
        started = perf_counter()
        hits = INDEX.search(case["query"], case["material"], mode=mode)
        elapsed_ms = (perf_counter() - started) * 1000
        expected = set(case["expected"])
        ids = [hit["id"] for hit in hits]
        matches = [index for index, item in enumerate(ids, 1) if item in expected]
        results.append({
            "query": case["query"], "expected": case["expected"], "returned": ids,
            "recall_at_3": len(matches) / len(expected) if expected else None,
            "reciprocal_rank": 1 / matches[0] if matches else 0,
            "abstained": not ids, "elapsed_ms": round(elapsed_ms, 4),
        })
    answerable = [case for case in results if case["expected"]]
    unanswerable = [case for case in results if not case["expected"]]
    return {
        "mode": mode,
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        "recall_at_3": round(mean(case["recall_at_3"] for case in answerable), 4) if answerable else None,
        "mrr": round(mean(case["reciprocal_rank"] for case in answerable), 4) if answerable else None,
        "abstention_rate": round(mean(case["abstained"] for case in unanswerable), 4) if unanswerable else None,
        "mean_latency_ms": round(mean(case["elapsed_ms"] for case in results), 4) if results else None,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("evals/retrieval_cases.json"))
    parser.add_argument("--out", type=Path, help="Write detailed JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent", action="store_true", help="Run fixed end-to-end Agent dialogues")
    mode.add_argument("--science", action="store_true", help="Run numerical reference and physics checks")
    parser.add_argument("--science-references", type=Path, default=Path("evals/scientific_references.json"))
    parser.add_argument("--baseline", type=Path, help="Compare a previous numerical report when using --science")
    parser.add_argument("--route-cases", type=Path, help="Routing feedback JSON fixtures for --agent")
    parser.add_argument("--modes", nargs="+", choices=("bm25", "hybrid", "fused", "reranked"),
                        default=("bm25", "hybrid"), help="Retrieval modes to compare on the same cases")
    args = parser.parse_args()
    if args.baseline and not args.science:
        parser.error("--baseline requires --science")
    if args.route_cases and not args.agent:
        parser.error("--route-cases requires --agent")
    if args.science:
        from .scientific_evaluation import run_science_evaluation

        raise SystemExit(0 if run_science_evaluation(
            args.science_references, args.out or Path("var/scientific-evaluation.json"), args.baseline,
        ) else 1)
    if args.agent:
        from .agent_evaluation import run_agent_evaluation

        raise SystemExit(0 if run_agent_evaluation(
            args.out or Path("var/agent-evaluation.json"), args.route_cases or Path("evals/route_regressions.json"),
        ) else 1)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    reports = [evaluate(cases, mode) for mode in args.modes]
    for report in reports:
        print(f"{report['mode']:7s} Recall@3={report['recall_at_3']}  "
              f"MRR={report['mrr']}  Abstention={report['abstention_rate']}  mean={report['mean_latency_ms']} ms")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
