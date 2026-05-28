"""Benchmark runner for accuracy, win-rate, cost, and safety reporting."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from evohive.engine.baseline import generate_baseline
from evohive.engine.claim_verifier import build_claim_verification_report
from evohive.engine.cost_tracker import CostTracker
from evohive.engine.evolution import run_evolution
from evohive.engine.pairwise_judge import pairwise_compare
from evohive.engine.router import route_problem
from evohive.engine.safety_gate import build_safety_gate
from evohive.engine.verification import build_verification_report
from evohive.llm.provider import (
    reset_session_cost_tracker,
    set_session_cost_phase,
    set_session_cost_tracker,
)
from evohive.models import EvolutionConfig, Solution


DEFAULT_BENCHMARK_DIMENSIONS = [
    {"name": "correctness", "weight": 0.45, "description": "Correctness against the question and gold answer"},
    {"name": "reasoning", "weight": 0.25, "description": "Soundness of reasoning and handling of constraints"},
    {"name": "specificity", "weight": 0.2, "description": "Specific and useful answer"},
    {"name": "risk_control", "weight": 0.1, "description": "Avoids unsupported or risky claims"},
]


class BenchmarkItem(BaseModel):
    id: str
    question: str
    category: str = "general"
    gold_answer: str = ""
    accepted_answers: list[str] = Field(default_factory=list)
    scoring: str = "contains"  # contains | exact_match | numeric | llm_judge | none
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkItemResult(BaseModel):
    id: str
    category: str
    question: str
    scoring: str
    route_decision: dict = Field(default_factory=dict)
    baseline_answer: str = ""
    evohive_answer: str = ""
    baseline_correct: bool | None = None
    evohive_correct: bool | None = None
    winner: str = "unknown"  # evohive | baseline | tie | unknown
    pairwise_confidence: float = 0.0
    pairwise_reason: str = ""
    baseline_cost: dict = Field(default_factory=dict)
    evohive_cost: dict = Field(default_factory=dict)
    baseline_latency_sec: float = 0.0
    evohive_latency_sec: float = 0.0
    claim_support_rate: float = 0.0
    safety_gate: dict = Field(default_factory=dict)
    error: str = ""


class BenchmarkReport(BaseModel):
    id: str
    version: str = "evohive-benchmark.v1"
    started_at: datetime
    finished_at: datetime | None = None
    dataset_path: str = ""
    summary: dict = Field(default_factory=dict)
    results: list[BenchmarkItemResult] = Field(default_factory=list)


def load_benchmark_dataset(path: str | Path) -> list[BenchmarkItem]:
    """Load a JSON or JSONL benchmark dataset."""
    dataset_path = Path(path)
    text = dataset_path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    raw_items: list[dict]
    if dataset_path.suffix.lower() == ".jsonl":
        raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        raw_items = data.get("items", data) if isinstance(data, dict) else data

    return [BenchmarkItem(**item) for item in raw_items]


def _normalize_answer(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return re.sub(r"[^\w\u4e00-\u9fff.%-]+", "", cleaned)


def _candidate_gold_answers(item: BenchmarkItem) -> list[str]:
    answers = []
    if item.gold_answer:
        answers.append(item.gold_answer)
    answers.extend(item.accepted_answers)
    return [answer for answer in answers if str(answer).strip()]


def _extract_numbers(text: str) -> list[float]:
    values = []
    for match in re.findall(r"[-+]?\d+(?:\.\d+)?", text or ""):
        try:
            values.append(float(match))
        except ValueError:
            continue
    return values


def score_answer_deterministic(answer: str, item: BenchmarkItem) -> bool | None:
    """Score answer without another model call."""
    scoring = (item.scoring or "contains").strip().lower()
    if scoring == "none":
        return None
    gold_answers = _candidate_gold_answers(item)
    if not gold_answers:
        return None

    normalized_answer = _normalize_answer(answer)
    normalized_gold = [_normalize_answer(gold) for gold in gold_answers]

    if scoring == "exact_match":
        return normalized_answer in normalized_gold
    if scoring == "contains":
        return any(gold and gold in normalized_answer for gold in normalized_gold)
    if scoring == "numeric":
        expected_values = _extract_numbers(gold_answers[0])
        answer_values = _extract_numbers(answer)
        if not expected_values or not answer_values:
            return False
        tolerance = float(item.metadata.get("numeric_tolerance", 1e-6))
        rel_tolerance = float(item.metadata.get("relative_tolerance", 0.01))
        for expected in expected_values:
            matched = False
            for actual in answer_values:
                absolute_ok = abs(actual - expected) <= tolerance
                relative_ok = abs(actual - expected) <= max(abs(expected) * rel_tolerance, tolerance)
                if absolute_ok or relative_ok:
                    matched = True
                    break
            if not matched:
                return False
        return True
    if scoring == "llm_judge":
        return None
    return any(gold and gold in normalized_answer for gold in normalized_gold)


def _claim_support_rate(claim_verification_report: dict) -> float:
    claims = list((claim_verification_report or {}).get("claims") or [])
    if not claims:
        return 0.0
    supported = sum(
        1 for claim in claims
        if claim.get("status") in {"supported", "partially_supported"}
    )
    return round(supported / len(claims), 4)


def _build_dimensions_text(dimensions: list[dict]) -> str:
    return "\n".join(
        f"- {dim['name']} (weight {dim['weight']}): {dim.get('description', dim['name'])}"
        for dim in dimensions
    )


async def _run_baseline_with_cost(problem: str, model: str) -> tuple[str, dict, float]:
    tracker = CostTracker()
    tokens = set_session_cost_tracker(tracker, phase="benchmark_baseline")
    started = time.perf_counter()
    try:
        answer = await generate_baseline(problem, model)
    finally:
        reset_session_cost_tracker(tokens)
    return answer, tracker.snapshot(), round(time.perf_counter() - started, 4)


async def _compare_answers(
    *,
    problem: str,
    baseline_answer: str,
    evohive_answer: str,
    judge_model: str,
    dimensions: list[dict],
) -> dict:
    if not baseline_answer or not evohive_answer:
        return {"winner": "unknown", "confidence": 0.0, "reason": "missing_answer"}
    comparison = await pairwise_compare(
        Solution(id="baseline", content=baseline_answer),
        Solution(id="evohive", content=evohive_answer),
        problem,
        judge_model,
        _build_dimensions_text(dimensions),
        debias=True,
    )
    winner_id = comparison.get("winner_id", "unknown")
    return {
        "winner": "evohive" if winner_id == "evohive" else "baseline" if winner_id == "baseline" else "unknown",
        "confidence": float(comparison.get("confidence", 0.0)),
        "reason": comparison.get("reason", ""),
    }


def _make_item_config(base_config: EvolutionConfig, item: BenchmarkItem) -> EvolutionConfig:
    data = base_config.model_dump()
    data["problem"] = item.question
    return EvolutionConfig(**data)


async def run_benchmark(
    *,
    dataset_path: str | Path,
    base_config: EvolutionConfig,
    baseline_model: str | None = None,
    judge_model: str | None = None,
    compare_with_judge: bool = True,
    max_items: int | None = None,
    save_results: bool = True,
    output_dir: str = "evohive_benchmarks",
) -> BenchmarkReport:
    """Run EvoHive against a baseline on a dataset and return a report."""
    items = load_benchmark_dataset(dataset_path)
    if max_items is not None:
        items = items[:max(0, max_items)]

    report = BenchmarkReport(
        id=f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}",
        started_at=datetime.now(),
        dataset_path=str(dataset_path),
    )
    baseline_model = baseline_model or base_config.thinker_model
    judge_model = judge_model or base_config.judge_model
    dimensions = base_config.judge_dimensions or DEFAULT_BENCHMARK_DIMENSIONS

    for item in items:
        result = BenchmarkItemResult(
            id=item.id,
            category=item.category,
            question=item.question,
            scoring=item.scoring,
            route_decision=route_problem(item.question),
        )
        try:
            baseline_answer, baseline_cost, baseline_latency = await _run_baseline_with_cost(
                item.question,
                baseline_model,
            )
            result.baseline_answer = baseline_answer
            result.baseline_cost = baseline_cost
            result.baseline_latency_sec = baseline_latency
            result.baseline_correct = score_answer_deterministic(baseline_answer, item)

            item_config = _make_item_config(base_config, item)
            started = time.perf_counter()
            run = await run_evolution(
                item_config,
                budget_limit=None,
                save_results=False,
            )
            result.evohive_latency_sec = round(time.perf_counter() - started, 4)
            result.evohive_answer = run.refined_top_solution or (
                run.final_top_solutions[0].get("content", "")
                if run.final_top_solutions else ""
            )
            result.evohive_cost = run.cost_breakdown
            result.evohive_correct = score_answer_deterministic(result.evohive_answer, item)
            result.claim_support_rate = _claim_support_rate(run.claim_verification_report)
            result.safety_gate = run.safety_gate

            if compare_with_judge:
                set_session_cost_phase("benchmark_pairwise")
                comparison = await _compare_answers(
                    problem=item.question,
                    baseline_answer=result.baseline_answer,
                    evohive_answer=result.evohive_answer,
                    judge_model=judge_model,
                    dimensions=dimensions,
                )
                result.winner = comparison["winner"]
                result.pairwise_confidence = comparison["confidence"]
                result.pairwise_reason = comparison["reason"]
            elif result.baseline_correct is not None and result.evohive_correct is not None:
                if result.evohive_correct and not result.baseline_correct:
                    result.winner = "evohive"
                elif result.baseline_correct and not result.evohive_correct:
                    result.winner = "baseline"
                else:
                    result.winner = "tie"
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
        report.results.append(result)

    report.finished_at = datetime.now()
    report.summary = summarize_benchmark_results(report.results)
    if save_results:
        save_benchmark_report(report, output_dir=output_dir)
    return report


def summarize_benchmark_results(results: list[BenchmarkItemResult]) -> dict:
    total = len(results)
    completed = [result for result in results if not result.error]
    deterministic_scored = [
        result for result in completed
        if result.baseline_correct is not None and result.evohive_correct is not None
    ]

    def _accuracy(which: str) -> float | None:
        if not deterministic_scored:
            return None
        correct = sum(1 for result in deterministic_scored if getattr(result, f"{which}_correct"))
        return round(correct / len(deterministic_scored), 4)

    def _avg(values: list[float]) -> float:
        clean = [value for value in values if value is not None and math.isfinite(value)]
        return round(sum(clean) / len(clean), 4) if clean else 0.0

    winners = {"evohive": 0, "baseline": 0, "tie": 0, "unknown": 0}
    for result in completed:
        winners[result.winner if result.winner in winners else "unknown"] += 1

    return {
        "total_items": total,
        "completed_items": len(completed),
        "failed_items": total - len(completed),
        "scored_items": len(deterministic_scored),
        "baseline_accuracy": _accuracy("baseline"),
        "evohive_accuracy": _accuracy("evohive"),
        "winner_counts": winners,
        "evohive_win_rate": round(winners["evohive"] / len(completed), 4) if completed else 0.0,
        "baseline_win_rate": round(winners["baseline"] / len(completed), 4) if completed else 0.0,
        "tie_rate": round(winners["tie"] / len(completed), 4) if completed else 0.0,
        "avg_claim_support_rate": _avg([result.claim_support_rate for result in completed]),
        "avg_baseline_latency_sec": _avg([result.baseline_latency_sec for result in completed]),
        "avg_evohive_latency_sec": _avg([result.evohive_latency_sec for result in completed]),
        "avg_baseline_cost": _avg([
            (result.baseline_cost or {}).get("total_cost", 0.0)
            for result in completed
        ]),
        "avg_evohive_cost": _avg([
            (result.evohive_cost or {}).get("total_cost", 0.0)
            for result in completed
        ]),
        "safety_gate_counts": {
            status: sum(1 for result in completed if (result.safety_gate or {}).get("status") == status)
            for status in ("pass", "warn", "fail")
        },
    }


def save_benchmark_report(report: BenchmarkReport, output_dir: str = "evohive_benchmarks") -> str:
    os.makedirs(output_dir, exist_ok=True)
    json_path = Path(output_dir) / f"{report.id}.json"
    md_path = Path(output_dir) / f"{report.id}.md"
    json_path.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    md_path.write_text(format_benchmark_markdown(report), encoding="utf-8")
    return str(json_path)


def format_benchmark_markdown(report: BenchmarkReport) -> str:
    summary = report.summary or {}
    lines = [
        "# EvoHive Benchmark Report",
        "",
        f"- **Benchmark ID**: `{report.id}`",
        f"- **Dataset**: `{report.dataset_path}`",
        f"- **Started**: {report.started_at.isoformat()}",
        f"- **Finished**: {report.finished_at.isoformat() if report.finished_at else 'N/A'}",
        "",
        "## Summary",
        "",
        f"- **Completed**: {summary.get('completed_items', 0)} / {summary.get('total_items', 0)}",
        f"- **Scored Items**: {summary.get('scored_items', 0)}",
        f"- **EvoHive Accuracy**: {_fmt_rate(summary.get('evohive_accuracy'))}",
        f"- **Baseline Accuracy**: {_fmt_rate(summary.get('baseline_accuracy'))}",
        f"- **EvoHive Win Rate**: {_fmt_rate(summary.get('evohive_win_rate'))}",
        f"- **Average Claim Support Rate**: {_fmt_rate(summary.get('avg_claim_support_rate'))}",
        f"- **Average EvoHive Cost**: ${summary.get('avg_evohive_cost', 0.0):.6f}",
        f"- **Average Baseline Cost**: ${summary.get('avg_baseline_cost', 0.0):.6f}",
        f"- **Average EvoHive Latency**: {summary.get('avg_evohive_latency_sec', 0.0):.2f}s",
        f"- **Average Baseline Latency**: {summary.get('avg_baseline_latency_sec', 0.0):.2f}s",
        "",
        "## Items",
        "",
        "| ID | Category | Route | Evo Correct | Base Correct | Winner | Safety | Support | Error |",
        "|----|----------|-------|-------------|--------------|--------|--------|---------|-------|",
    ]
    for result in report.results:
        route = (result.route_decision or {}).get("route", "")
        safety = (result.safety_gate or {}).get("status", "")
        lines.append(
            f"| {result.id} | {result.category} | {route} | "
            f"{_fmt_bool(result.evohive_correct)} | {_fmt_bool(result.baseline_correct)} | "
            f"{result.winner} | {safety} | {_fmt_rate(result.claim_support_rate)} | "
            f"{(result.error or '').replace('|', '/')} |"
        )
    lines.append("")
    return "\n".join(lines)


def _fmt_bool(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "n/a"


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def build_baseline_verification(answer: str, problem: str) -> dict:
    """Expose baseline claim verification for external callers."""
    verification = build_verification_report(
        problem=problem,
        final_answer=answer,
        lineage_graph={},
        search_context="",
    )
    claim_report = build_claim_verification_report(
        verification_report=verification,
        search_context="",
    )
    return {
        "verification_report": verification,
        "claim_verification_report": claim_report,
        "safety_gate": build_safety_gate(claim_report),
    }
