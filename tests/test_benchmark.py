import json
from datetime import datetime

import pytest

from evohive.engine.benchmark import (
    BenchmarkItem,
    load_benchmark_dataset,
    run_benchmark,
    score_answer_deterministic,
    summarize_benchmark_results,
)
from evohive.engine.router import route_problem
from evohive.engine.safety_gate import build_safety_gate
from evohive.models import EvolutionConfig, EvolutionRun


def test_score_answer_contains_accepts_gold_fragment():
    item = BenchmarkItem(
        id="fact-1",
        question="Capital of France?",
        gold_answer="Paris",
        scoring="contains",
    )

    assert score_answer_deterministic("The answer is Paris.", item) is True
    assert score_answer_deterministic("The answer is Lyon.", item) is False


def test_score_answer_numeric_uses_relative_tolerance():
    item = BenchmarkItem(
        id="num-1",
        question="What is 10% of 250?",
        gold_answer="25",
        scoring="numeric",
        metadata={"relative_tolerance": 0.02},
    )

    assert score_answer_deterministic("It is about 25.2", item) is True
    assert score_answer_deterministic("It is 31", item) is False


def test_load_benchmark_dataset_jsonl(tmp_path):
    path = tmp_path / "bench.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"id": "a", "question": "Q1", "gold_answer": "A1"}),
            json.dumps({"id": "b", "question": "Q2", "gold_answer": "A2"}),
        ]),
        encoding="utf-8",
    )

    items = load_benchmark_dataset(path)

    assert [item.id for item in items] == ["a", "b"]


def test_route_problem_uses_single_model_for_simple_questions():
    decision = route_problem("巴黎是哪个国家的首都？")

    assert decision["route"] in {"single_model", "single_model_with_verifier"}
    assert "complexity_score" in decision


def test_route_problem_uses_evolution_for_multi_constraint_questions():
    decision = route_problem(
        "请设计一个多约束产品策略，比较成本、风险、执行路径和三个月路线图。"
    )

    assert decision["route"] == "evolution"


def test_safety_gate_fails_low_support():
    gate = build_safety_gate({
        "claims": [
            {"id": "c1", "text": "A", "status": "weakly_supported", "next_action": "run_external_source_check"},
            {"id": "c2", "text": "B", "status": "needs_verifier", "next_action": "run_external_source_check"},
        ]
    })

    assert gate["status"] == "fail"
    assert gate["reason"] == "low_claim_support"


def test_summarize_benchmark_results_accuracy_and_wins():
    from evohive.engine.benchmark import BenchmarkItemResult

    summary = summarize_benchmark_results([
        BenchmarkItemResult(
            id="1",
            category="fact",
            question="Q",
            scoring="contains",
            baseline_correct=False,
            evohive_correct=True,
            winner="evohive",
            claim_support_rate=1.0,
        ),
        BenchmarkItemResult(
            id="2",
            category="fact",
            question="Q",
            scoring="contains",
            baseline_correct=True,
            evohive_correct=True,
            winner="tie",
            claim_support_rate=0.5,
        ),
    ])

    assert summary["evohive_accuracy"] == 1.0
    assert summary["baseline_accuracy"] == 0.5
    assert summary["evohive_win_rate"] == 0.5
    assert summary["avg_claim_support_rate"] == 0.75


@pytest.mark.asyncio
async def test_run_benchmark_builds_report(monkeypatch, tmp_path):
    dataset = tmp_path / "bench.json"
    dataset.write_text(json.dumps([
        {
            "id": "capital",
            "category": "fact",
            "question": "Capital of France?",
            "gold_answer": "Paris",
            "scoring": "contains",
        }
    ]), encoding="utf-8")

    async def fake_baseline(problem, model):
        return "The answer is Lyon."

    async def fake_evolution(config, **kwargs):
        now = datetime.now()
        return EvolutionRun(
            id="run-1",
            config=config,
            started_at=now,
            finished_at=now,
            final_top_solutions=[{"id": "s1", "content": "The answer is Paris.", "fitness": 0.9}],
            refined_top_solution="The answer is Paris.",
            cost_breakdown={"total_cost": 0.002, "total_calls": 2},
            claim_verification_report={
                "claims": [
                    {
                        "id": "c1",
                        "text": "Paris is the answer.",
                        "status": "supported",
                        "next_action": "no_extra_verifier_needed",
                    }
                ]
            },
            safety_gate={
                "status": "pass",
                "support_rate": 1.0,
            },
        )

    async def fake_pairwise(*args, **kwargs):
        return {
            "winner_id": "evohive",
            "loser_id": "baseline",
            "confidence": 0.9,
            "reason": "Correct answer.",
        }

    monkeypatch.setattr("evohive.engine.benchmark.generate_baseline", fake_baseline)
    monkeypatch.setattr("evohive.engine.benchmark.run_evolution", fake_evolution)
    monkeypatch.setattr("evohive.engine.benchmark.pairwise_compare", fake_pairwise)

    report = await run_benchmark(
        dataset_path=dataset,
        base_config=EvolutionConfig(
            problem="placeholder",
            population_size=2,
            generations=1,
            enable_swarm=False,
            enable_red_team=False,
            enable_debate=False,
            enable_pressure_test=False,
        ),
        output_dir=str(tmp_path),
    )

    assert report.summary["evohive_accuracy"] == 1.0
    assert report.summary["baseline_accuracy"] == 0.0
    assert report.summary["winner_counts"]["evohive"] == 1
    assert (tmp_path / f"{report.id}.json").exists()
    assert (tmp_path / f"{report.id}.md").exists()
