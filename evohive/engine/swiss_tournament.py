"""瑞士轮锦标赛 — O(N log N) 的高效 Elo 排名

替代全配对 O(N²) 的 Elo 锦标赛，保持排名准确性的同时大幅降低 API 调用量。
原理: 每轮将战绩相近的选手配对，经过 log₂(N) 轮即可近似全排序。
"""

import asyncio
import math
from evohive.models import Solution
from evohive.engine.pairwise_judge import apply_pairwise_result_to_elo, pairwise_jury_compare


async def run_swiss_tournament(
    solutions: list[Solution],
    problem: str,
    judge_models: list[str],
    dimensions_text: str,
    max_rounds: int = 0,
    on_progress: callable = None,
) -> dict[str, float]:
    """Run a Swiss-system Elo tournament.

    Swiss system pairs players with similar records each round.
    After ~log2(N) rounds, ranking is approximately correct.

    Args:
        solutions: Solutions to rank
        problem: Problem statement
        judge_models: Judge models
        dimensions_text: Evaluation dimensions
        max_rounds: Max rounds (0 = auto: ceil(log2(N)) + 2)

    Returns:
        Dict mapping solution_id to Elo rating
    """
    n = len(solutions)
    if n < 2:
        return {s.id: 1500.0 for s in solutions}

    # Auto-determine rounds
    if max_rounds <= 0:
        max_rounds = min(max(3, math.ceil(math.log2(n)) + 2), n - 1)

    # Initialize ratings
    ratings = {s.id: 1500.0 for s in solutions}
    sol_map = {s.id: s for s in solutions}

    # Track matchup history to avoid repeats
    played_pairs: set[tuple[str, str]] = set()

    sem = asyncio.Semaphore(20)

    async def compare_with_limit(sol_a, sol_b):
        async with sem:
            return await pairwise_jury_compare(
                sol_a,
                sol_b,
                problem,
                judge_models,
                dimensions_text,
            )

    for round_num in range(max_rounds):
        # Sort by rating (descending)
        sorted_ids = sorted(ratings.keys(), key=lambda x: ratings[x], reverse=True)

        # Pair adjacent players (Swiss pairing)
        pairs = []
        used = set()

        for i in range(len(sorted_ids)):
            if sorted_ids[i] in used:
                continue

            # Find best opponent: next unused player we haven't played yet
            best_j = None
            for j in range(i + 1, len(sorted_ids)):
                if sorted_ids[j] in used:
                    continue
                pair_key = tuple(sorted([sorted_ids[i], sorted_ids[j]]))
                if pair_key not in played_pairs:
                    best_j = j
                    break

            # If all played, allow repeat with nearest
            if best_j is None:
                for j in range(i + 1, len(sorted_ids)):
                    if sorted_ids[j] not in used:
                        best_j = j
                        break

            if best_j is not None:
                id_a, id_b = sorted_ids[i], sorted_ids[best_j]
                pairs.append((sol_map[id_a], sol_map[id_b]))
                used.add(id_a)
                used.add(id_b)
                pair_key = tuple(sorted([id_a, id_b]))
                played_pairs.add(pair_key)

        if not pairs:
            break

        # Run all pairs for this round with each judge (concurrent)
        tasks = []
        for sol_a, sol_b in pairs:
            tasks.append(compare_with_limit(sol_a, sol_b))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Update Elo
        for result in results:
            if isinstance(result, Exception) or not isinstance(result, dict):
                continue

            apply_pairwise_result_to_elo(ratings, result)

        # Emit round progress
        if on_progress:
            try:
                on_progress(round_num + 1, max_rounds, len(pairs),
                            {sid: round(r, 1) for sid, r in sorted(ratings.items(), key=lambda x: -x[1])[:5]})
            except Exception:
                pass

    return ratings
