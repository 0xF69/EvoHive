import json
import pytest

from evohive.engine.role_memory import append_role_memory, find_similar_role_plans
from evohive.engine.role_planner import build_thinkers_from_role_plan, validate_role_plan
from evohive.models import EvolutionConfig, EvolutionRun


def test_validate_role_plan_removes_unknown_roles_and_adds_safety():
    plan = validate_role_plan(
        {
            "scenario": "defi_research",
            "risk_level": "high",
            "roles": [
                {"role_id": "made_up_role", "weight": 0.8},
                {"role_id": "market_sentiment_analyst", "weight": 0.2},
            ],
        },
        population_size=6,
    )

    role_ids = {role["role_id"] for role in plan["roles"]}

    assert "made_up_role" not in role_ids
    assert role_ids & {"risk_reviewer", "security_reviewer"}
    assert role_ids & {"onchain_data_analyst", "tokenomics_researcher"}
    assert round(sum(role["weight"] for role in plan["roles"]), 4) == 1.0


def test_build_thinkers_from_role_plan_respects_population_size():
    plan = validate_role_plan(
        {
            "scenario": "product_strategy",
            "roles": [
                {"role_id": "product_strategist", "weight": 0.7, "focus": "roadmap"},
                {"role_id": "contrarian_reviewer", "weight": 0.3, "focus": "risk"},
            ],
        },
        population_size=5,
    )

    thinkers = build_thinkers_from_role_plan(
        problem="Design a launch strategy",
        role_plan=plan,
        population_size=5,
        models=["deepseek/deepseek-chat", "openai/gpt-4o-mini"],
    )

    assert len(thinkers) == 5
    assert all(t.role_id for t in thinkers)
    assert {t.model for t in thinkers} == {"deepseek/deepseek-chat", "openai/gpt-4o-mini"}


def test_role_memory_finds_similar_successful_plan(tmp_path):
    path = tmp_path / "role_memory.jsonl"
    append_role_memory(
        path=str(path),
        problem="Analyze whether a DeFi lending protocol is investable",
        role_plan={"scenario": "defi_research", "roles": [{"role_id": "onchain_data_analyst", "weight": 0.5}]},
        outcome={"quality_score": 0.9},
    )

    matches = find_similar_role_plans(
        "DeFi protocol investment analysis",
        path=str(path),
        limit=1,
    )

    assert len(matches) == 1
    assert matches[0]["role_plan"]["scenario"] == "defi_research"


@pytest.mark.asyncio
async def test_run_evolution_role_planning_writes_memory(monkeypatch, tmp_path):
    from evohive.engine.evolution import run_evolution

    async def fake_plan_roles(problem, *, model, population_size, memory_path):
        return validate_role_plan(
            {
                "scenario": "general_decision",
                "roles": [
                    {"role_id": "logic_researcher", "weight": 0.6},
                    {"role_id": "risk_reviewer", "weight": 0.4},
                ],
            },
            population_size=population_size,
        )

    async def fake_generate_initial_solutions(problem, thinkers):
        from evohive.models import Solution

        return [
            Solution(
                id=f"s{i}",
                content=f"Solution {i}",
                generation=0,
                thinker_id=thinker.id,
                role_id=thinker.role_id,
                role_weight=thinker.role_weight,
                role_confidence=thinker.role_confidence,
                fitness=0.8 - i * 0.1,
                raw_fitness=0.8 - i * 0.1,
            )
            for i, thinker in enumerate(thinkers)
        ]

    async def fake_evaluate_population(solutions, *args, **kwargs):
        from evohive.models import StableJudgment, DimensionScore

        judgments = []
        for solution in solutions:
            solution.fitness = solution.fitness or 0.7
            solution.raw_fitness = solution.raw_fitness or 0.7
            judgments.append(StableJudgment(
                solution_id=solution.id,
                median_scores=[DimensionScore(name="quality", score=7, reason="ok", weight=1.0)],
                raw_fitness=solution.raw_fitness,
                final_fitness=solution.fitness,
            ))
        return judgments

    async def fake_preflight(models, timeout=10.0):
        return {"ok": list(models), "failed": []}

    async def fake_generate_baseline(problem, model):
        return "baseline"

    async def fake_pairwise(*args, **kwargs):
        return {"winner_id": "s0", "loser_id": "baseline", "confidence": 0.8, "reason": "ok"}

    monkeypatch.setattr("evohive.engine.evolution.plan_roles", fake_plan_roles)
    monkeypatch.setattr("evohive.engine.evolution.generate_initial_solutions", fake_generate_initial_solutions)
    monkeypatch.setattr("evohive.engine.evolution.evaluate_population", fake_evaluate_population)
    monkeypatch.setattr("evohive.engine.evolution.preflight_check", fake_preflight)
    monkeypatch.setattr("evohive.engine.evolution.generate_baseline", fake_generate_baseline)
    monkeypatch.setattr("evohive.engine.evolution.pairwise_compare", fake_pairwise)
    monkeypatch.setattr("evohive.engine.evolution.build_verification_report", lambda **kwargs: {"claims": []})

    config = EvolutionConfig(
        problem="Make a decision",
        population_size=3,
        generations=0,
        mode="fast",
        enable_swarm=False,
        enable_pairwise_judge=False,
        enable_elimination_memory=False,
        enable_diversity_guard=False,
        enable_fresh_blood=False,
        enable_red_team=False,
        enable_debate=False,
        enable_pressure_test=False,
        enable_role_planning=True,
        role_memory_path=str(tmp_path / "memory.jsonl"),
        judge_dimensions=[{"name": "quality", "weight": 1.0, "description": "quality"}],
    )

    run = await run_evolution(config, save_results=False)

    assert run.role_plan["scenario"] == "general_decision"
    assert (tmp_path / "memory.jsonl").exists()
    record = json.loads((tmp_path / "memory.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["role_plan"]["scenario"] == "general_decision"
