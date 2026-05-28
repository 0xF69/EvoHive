"""Pairwise comparison + blind-jury Elo rating."""

import asyncio
import math

from evohive.llm import call_llm, extract_json
from evohive.models import Solution
from evohive.prompts.pairwise_prompts import PAIRWISE_SYSTEM, PAIRWISE_USER


MINORITY_CHALLENGE_SYSTEM = """You are a minority-report reviewer.
You only see the two anonymous solutions and the weak points from the current minority side.
Your job is to stress-test the current majority, not to follow it.
Return compact valid JSON only."""

MINORITY_CHALLENGE_USER = """Problem:
{problem}

Solution A:
---
{solution_a}
---

Solution B:
---
{solution_b}
---

Initial private vote counts:
{vote_counts}

Current majority: {majority_label}
Current minority: {minority_label}

Minority reasons:
{minority_reasons}

Write the strongest challenge against the current majority.
Return:
{{"challenge": "specific challenge against the majority", "key_risk": "main risk if majority is wrong"}}"""


def _elo_expected(rating_a: float, rating_b: float) -> float:
    """Calculate expected score for player A."""
    return 1.0 / (1.0 + math.pow(10, (rating_b - rating_a) / 400))


def _elo_update(rating: float, expected: float, actual: float, k: float = 32) -> float:
    """Update Elo rating."""
    return rating + k * (actual - expected)


def _fallback_winner(sol_a: Solution, sol_b: Solution) -> str:
    """Deterministic fallback when a ballot cannot be parsed."""
    if sol_a.fitness != sol_b.fitness:
        return sol_a.id if sol_a.fitness > sol_b.fitness else sol_b.id
    if len(sol_a.content or "") != len(sol_b.content or ""):
        return sol_a.id if len(sol_a.content or "") > len(sol_b.content or "") else sol_b.id
    return min(sol_a.id, sol_b.id)


async def _private_ballot(
    *,
    sol_a: Solution,
    sol_b: Solution,
    problem: str,
    model: str,
    dimensions_text: str,
    reversed_order: bool = False,
    challenge: str = "",
) -> dict:
    """Ask one judge for one private vote.

    The judge receives anonymous labels only and never sees other votes.
    """
    first = sol_b if reversed_order else sol_a
    second = sol_a if reversed_order else sol_b
    system = PAIRWISE_SYSTEM.format(dimensions_text=dimensions_text)
    user = PAIRWISE_USER.format(
        problem=problem,
        solution_a=first.content[:3000],
        solution_b=second.content[:3000],
    )
    if challenge:
        user += (
            "\n\nMinority challenge to consider before voting:\n"
            f"{challenge}\n\n"
            "Vote independently after considering this challenge. Do not copy the challenge blindly."
        )
    response = await call_llm(
        model=model,
        system_prompt=system,
        user_prompt=user,
        temperature=0.3,
        max_tokens=800,
        json_mode=True,
    )
    data = extract_json(response)
    winner_label = str((data or {}).get("winner", "")).strip().upper()
    if winner_label not in {"A", "B"}:
        winner_id = _fallback_winner(sol_a, sol_b)
        return {
            "model": model,
            "winner_id": winner_id,
            "confidence": 0.5,
            "reason": "评审解析失败，使用确定性兜底票",
            "reversed_order": reversed_order,
            "fallback": True,
        }

    if winner_label == "A":
        winner_id = first.id
    else:
        winner_id = second.id
    return {
        "model": model,
        "winner_id": winner_id,
        "confidence": float((data or {}).get("confidence", 0.7)),
        "reason": (data or {}).get("reason", ""),
        "reversed_order": reversed_order,
        "fallback": False,
    }


def _consensus_level(margin: float) -> str:
    if margin >= 0.67:
        return "high"
    if margin >= 0.34:
        return "medium"
    return "low"


def _aggregate_ballots(
    sol_a: Solution,
    sol_b: Solution,
    ballots: list[dict],
    *,
    phase: str = "initial",
    challenge_report: dict | None = None,
) -> dict:
    counts = {sol_a.id: 0, sol_b.id: 0}
    confidence_sums = {sol_a.id: 0.0, sol_b.id: 0.0}
    reasons = []
    for ballot in ballots:
        winner_id = ballot.get("winner_id")
        if winner_id not in counts:
            winner_id = _fallback_winner(sol_a, sol_b)
        counts[winner_id] += 1
        confidence_sums[winner_id] += float(ballot.get("confidence", 0.5) or 0.5)
        if ballot.get("reason"):
            reasons.append(f"{ballot.get('model', 'judge')}: {ballot['reason']}")

    if counts[sol_a.id] > counts[sol_b.id]:
        winner_id, loser_id = sol_a.id, sol_b.id
    elif counts[sol_b.id] > counts[sol_a.id]:
        winner_id, loser_id = sol_b.id, sol_a.id
    elif confidence_sums[sol_a.id] > confidence_sums[sol_b.id]:
        winner_id, loser_id = sol_a.id, sol_b.id
    elif confidence_sums[sol_b.id] > confidence_sums[sol_a.id]:
        winner_id, loser_id = sol_b.id, sol_a.id
    else:
        winner_id = _fallback_winner(sol_a, sol_b)
        loser_id = sol_b.id if winner_id == sol_a.id else sol_a.id

    total_votes = max(1, len(ballots))
    winner_votes = counts[winner_id]
    avg_confidence = confidence_sums[winner_id] / max(1, winner_votes)
    margin = abs(counts[sol_a.id] - counts[sol_b.id]) / total_votes
    consensus = _consensus_level(margin)
    confidence = min(1.0, max(0.5, avg_confidence * 0.75 + margin * 0.25))

    return {
        "winner_id": winner_id,
        "loser_id": loser_id,
        "is_tie": False,
        "reason": "Blind majority vote. " + " | ".join(reasons[:3]),
        "confidence": round(confidence, 4),
        "vote_margin": round(margin, 4),
        "consensus": consensus,
        "phase": phase,
        "vote_counts": counts,
        "ballots": ballots,
        "challenge_report": challenge_report or {},
    }


async def _minority_challenge(
    *,
    sol_a: Solution,
    sol_b: Solution,
    problem: str,
    model: str,
    aggregate: dict,
) -> dict:
    counts = aggregate.get("vote_counts", {})
    majority_id = aggregate.get("winner_id")
    minority_id = sol_b.id if majority_id == sol_a.id else sol_a.id
    majority_label = "A" if majority_id == sol_a.id else "B"
    minority_label = "A" if minority_id == sol_a.id else "B"
    minority_reasons = [
        ballot.get("reason", "")
        for ballot in aggregate.get("ballots", [])
        if ballot.get("winner_id") == minority_id and ballot.get("reason")
    ]
    response = await call_llm(
        model=model,
        system_prompt=MINORITY_CHALLENGE_SYSTEM,
        user_prompt=MINORITY_CHALLENGE_USER.format(
            problem=problem,
            solution_a=sol_a.content[:2400],
            solution_b=sol_b.content[:2400],
            vote_counts=counts,
            majority_label=majority_label,
            minority_label=minority_label,
            minority_reasons="\n".join(f"- {reason}" for reason in minority_reasons[:5]) or "No minority reason parsed.",
        ),
        temperature=0.4,
        max_tokens=700,
        json_mode=True,
    )
    data = extract_json(response) or {}
    challenge = str(data.get("challenge") or "").strip()
    key_risk = str(data.get("key_risk") or "").strip()
    if not challenge:
        challenge = "Minority challenge could not be parsed; judges should re-check the majority's weakest assumption."
    return {
        "version": "minority-challenge.v1",
        "majority_id": majority_id,
        "minority_id": minority_id,
        "majority_label": majority_label,
        "minority_label": minority_label,
        "challenge": challenge,
        "key_risk": key_risk,
    }


async def pairwise_jury_compare(
    sol_a: Solution,
    sol_b: Solution,
    problem: str,
    judge_models: list[str],
    dimensions_text: str,
    *,
    ballots_per_model: int = 1,
    challenge_on_low_consensus: bool = True,
) -> dict:
    """Run independent private judge votes and aggregate by majority."""
    models = list(judge_models or [])
    if not models:
        models = ["deepseek/deepseek-chat"]

    tasks = []
    ballot_index = 0
    for model in models:
        for _ in range(max(1, ballots_per_model)):
            tasks.append(_private_ballot(
                sol_a=sol_a,
                sol_b=sol_b,
                problem=problem,
                model=model,
                dimensions_text=dimensions_text,
                reversed_order=bool(ballot_index % 2),
            ))
            ballot_index += 1

    # Keep the total number of private ballots odd so majority always resolves.
    if len(tasks) % 2 == 0:
        tasks.append(_private_ballot(
            sol_a=sol_a,
            sol_b=sol_b,
            problem=problem,
            model=models[0],
            dimensions_text=dimensions_text,
            reversed_order=bool(ballot_index % 2),
        ))

    ballots = await asyncio.gather(*tasks, return_exceptions=True)
    clean_ballots = [
        ballot for ballot in ballots
        if isinstance(ballot, dict)
    ]
    if not clean_ballots:
        winner_id = _fallback_winner(sol_a, sol_b)
        loser_id = sol_b.id if winner_id == sol_a.id else sol_a.id
        clean_ballots = [{
            "model": "fallback",
            "winner_id": winner_id,
            "confidence": 0.5,
            "reason": "所有私密裁判票失败，使用确定性兜底票",
            "fallback": True,
        }]
        return {
            "winner_id": winner_id,
            "loser_id": loser_id,
            "is_tie": False,
            "reason": clean_ballots[0]["reason"],
            "confidence": 0.5,
            "vote_counts": {sol_a.id: int(winner_id == sol_a.id), sol_b.id: int(winner_id == sol_b.id)},
            "ballots": clean_ballots,
            "vote_margin": 1.0,
            "consensus": "high",
            "phase": "fallback",
            "challenge_report": {},
        }

    initial = _aggregate_ballots(sol_a, sol_b, clean_ballots, phase="initial")
    if not challenge_on_low_consensus or initial["consensus"] != "low":
        return initial

    challenge_model = models[0]
    try:
        challenge_report = await _minority_challenge(
            sol_a=sol_a,
            sol_b=sol_b,
            problem=problem,
            model=challenge_model,
            aggregate=initial,
        )
    except Exception as exc:
        initial["challenge_report"] = {"error": str(exc)}
        return initial

    revote_tasks = []
    revote_count = max(1, len(clean_ballots))
    for index in range(revote_count):
        model = models[index % len(models)]
        revote_tasks.append(_private_ballot(
            sol_a=sol_a,
            sol_b=sol_b,
            problem=problem,
            model=model,
            dimensions_text=dimensions_text,
            reversed_order=bool((len(clean_ballots) + index) % 2),
            challenge=challenge_report["challenge"],
        ))
    if len(revote_tasks) % 2 == 0:
        revote_tasks.append(_private_ballot(
            sol_a=sol_a,
            sol_b=sol_b,
            problem=problem,
            model=models[0],
            dimensions_text=dimensions_text,
            reversed_order=bool((len(clean_ballots) + len(revote_tasks)) % 2),
            challenge=challenge_report["challenge"],
        ))
    revote_results = await asyncio.gather(*revote_tasks, return_exceptions=True)
    revote_ballots = [
        ballot for ballot in revote_results
        if isinstance(ballot, dict)
    ]
    if not revote_ballots:
        initial["challenge_report"] = challenge_report
        return initial

    final = _aggregate_ballots(
        sol_a,
        sol_b,
        revote_ballots,
        phase="revote",
        challenge_report=challenge_report,
    )
    final["initial_vote_counts"] = initial["vote_counts"]
    final["revote_counts"] = {
        sol_a.id: sum(1 for ballot in revote_ballots if ballot.get("winner_id") == sol_a.id),
        sol_b.id: sum(1 for ballot in revote_ballots if ballot.get("winner_id") == sol_b.id),
    }
    return final


async def pairwise_compare(
    sol_a: Solution,
    sol_b: Solution,
    problem: str,
    model: str,
    dimensions_text: str,
    debias: bool = True,
) -> dict:
    """Compare two solutions using private ballots.

    With ``debias=True`` the same judge model casts three independent blind
    ballots with alternating A/B order, then majority vote decides the winner.
    """
    ballots_per_model = 3 if debias else 1
    return await pairwise_jury_compare(
        sol_a,
        sol_b,
        problem,
        [model],
        dimensions_text,
        ballots_per_model=ballots_per_model,
    )


def apply_pairwise_result_to_elo(ratings: dict[str, float], result: dict) -> None:
    """Apply one majority comparison to Elo ratings."""
    if not isinstance(result, dict):
        return
    winner_id = result.get("winner_id")
    loser_id = result.get("loser_id")
    if winner_id not in ratings or loser_id not in ratings:
        return

    expected_winner = _elo_expected(ratings[winner_id], ratings[loser_id])
    expected_loser = _elo_expected(ratings[loser_id], ratings[winner_id])
    ratings[winner_id] = _elo_update(ratings[winner_id], expected_winner, 1.0)
    ratings[loser_id] = _elo_update(ratings[loser_id], expected_loser, 0.0)


async def run_elo_tournament(
    solutions: list[Solution],
    problem: str,
    judge_models: list[str],
    dimensions_text: str,
    rounds_per_pair: int = 1,
) -> dict[str, float]:
    """Run a full Elo tournament with blind majority judging per pair."""
    if len(solutions) < 2:
        return {s.id: 1500.0 for s in solutions}

    ratings = {s.id: 1500.0 for s in solutions}
    pairs = []
    for i in range(len(solutions)):
        for j in range(i + 1, len(solutions)):
            pairs.append((solutions[i], solutions[j]))

    sem = asyncio.Semaphore(20)

    async def compare_with_limit(sol_a, sol_b):
        async with sem:
            return await pairwise_jury_compare(
                sol_a,
                sol_b,
                problem,
                judge_models,
                dimensions_text,
                ballots_per_model=max(1, rounds_per_pair),
            )

    results = await asyncio.gather(
        *[compare_with_limit(sol_a, sol_b) for sol_a, sol_b in pairs],
        return_exceptions=True,
    )

    for result in results:
        if isinstance(result, Exception) or not isinstance(result, dict):
            continue
        apply_pairwise_result_to_elo(ratings, result)

    return ratings


def apply_elo_to_solutions(solutions: list[Solution], elo_ratings: dict[str, float]):
    """Normalize Elo ratings to 0-1 and apply as fitness scores."""
    if not elo_ratings:
        return

    min_elo = min(elo_ratings.values())
    max_elo = max(elo_ratings.values())
    elo_range = max_elo - min_elo if max_elo > min_elo else 1.0

    for sol in solutions:
        if sol.id in elo_ratings:
            normalized = (elo_ratings[sol.id] - min_elo) / elo_range
            if sol.fitness > 0:
                sol.fitness = sol.fitness * 0.4 + normalized * 0.6
            else:
                sol.fitness = normalized
            sol.raw_fitness = sol.fitness


async def run_tournament(
    solutions: list[Solution],
    problem: str,
    judge_models: list[str],
    dimensions_text: str,
    use_swiss: bool = True,
) -> dict[str, float]:
    """Unified tournament interface."""
    n = len(solutions)
    if n <= 10 and not use_swiss:
        return await run_elo_tournament(solutions, problem, judge_models, dimensions_text)

    from evohive.engine.swiss_tournament import run_swiss_tournament
    return await run_swiss_tournament(solutions, problem, judge_models, dimensions_text)
